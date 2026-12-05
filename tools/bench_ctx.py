#!/usr/bin/env python3
"""Context-depth benchmark for a running Qwen4-35B-A3B gufo server (OpenAI API).

Measures, per request, both client-side and server-side numbers:
  - TTFT (client wall clock to first content token, and server ttft_ms)
  - prefill tok/s (prompt_tokens / server prefill_ms, and prompt_tokens / client TTFT)
  - decode tok/s (client: (n-1)/(t_last - t_first); server: completion_tokens_per_second)
  - DFlash2 draft acceptance

Phases:
  1. short-context regimes (code, prose, lists) x N repeats
  2. depth sweep 1k..200k: for each depth a unique salted filler context (real
     source code and docs from a local source tree, not repeated sentences),
     followed by each regime's task. The first regime at each depth is a cold
     prefill; the following regimes share the same context, so they show what
     the prefix cache gives you (cached TTFT) plus decode speed at that depth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from telemetry import TelemetrySampler  # noqa: E402

REGIMES: dict[str, str] = {
    "code": (
        "Write a complete Python implementation of a thread-safe LRU cache with TTL "
        "expiration using a doubly linked list and a dictionary. Include get, put, delete, "
        "purge_expired, type hints, docstrings, and a test function with several asserts."
    ),
    "prose": (
        "Write a detailed essay explaining how hash maps work under the hood: hash functions, "
        "separate chaining versus open addressing (linear probing, Robin Hood hashing), load "
        "factor, dynamic resizing, and worst-case adversarial behaviour. Use flowing paragraphs, "
        "no bullet points and no code."
    ),
    "lists": "Count from 1 to 400, one number per line, with no extra text.",
}

CORPUS_EXT = {".cpp", ".h", ".c", ".py", ".md"}


def post_json(url: str, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def server_root(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def count_tokens(base_url: str, text: str) -> int:
    return len(post_json(server_root(base_url) + "/tokenize", {"content": text}, timeout=600)["tokens"])


class Corpus:
    """Real, non-repeating text (source files and docs from a checkout) with per-file token counts."""

    def __init__(self, base_url: str, root: Path, dirs: list[str], cache_path: Path) -> None:
        files: list[Path] = []
        for d in dirs or ["."]:
            for p in sorted((root / d).rglob("*")):
                if any(part in (".git", "build", "node_modules") for part in p.parts):
                    continue
                if p.is_file() and p.suffix in CORPUS_EXT and 2_000 < p.stat().st_size < 120_000:
                    files.append(p)
        cache: dict[str, int] = {}
        if cache_path.exists():
            cache = json.loads(cache_path.read_text())
        self.docs: list[tuple[str, str, int]] = []  # (relpath, text, tokens)
        for p in files:
            rel = str(p.relative_to(root))
            text = p.read_text(errors="replace")
            key = f"{rel}:{hashlib.sha1(text.encode()).hexdigest()[:12]}"
            if key not in cache:
                cache[key] = count_tokens(base_url, f"\n\n===== FILE: {rel} =====\n{text}")
            self.docs.append((rel, text, cache[key]))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
        self.total_tokens = sum(t for _, _, t in self.docs)

    def build(self, budget: int, seed: str) -> str:
        """Concatenate shuffled files up to ~budget tokens, trimming the last one by chars."""
        order = list(range(len(self.docs)))
        random.Random(seed).shuffle(order)
        parts: list[str] = []
        used = 0
        for i in order:
            rel, text, tok = self.docs[i]
            block = f"\n\n===== FILE: {rel} =====\n{text}"
            if used + tok <= budget:
                parts.append(block)
                used += tok
                continue
            remaining = budget - used
            if remaining > 64:
                chars = int(len(block) * remaining / tok)
                parts.append(block[:chars])
            break
        return "".join(parts)


def make_prompt(filler: str, salt: str, task: str) -> str:
    return (
        f"[session {salt}] Below is a dump of source files and documentation from a C++ project. "
        "It is background reference only.\n"
        f"{filler}\n\n===== END OF FILES =====\n\n"
        f"Ignore the files above for this request. Task: {task}"
    )


def stream_chat(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = t_last = None
    text: list[str] = []
    usage: dict[str, Any] = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                c = (ch.get("delta") or {}).get("content") or ""
                if c:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    text.append(c)
    t_end = time.perf_counter()
    out = "".join(text)
    g = usage.get("gufo") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int(usage.get("cached_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    dec_span = (t_last - t_first) if (t_first and t_last and t_last > t_first) else None
    prefill_ms = float(g.get("prefill_ms") or 0.0)
    prefilled = int(g.get("prefill_tokens") or (pt - cached))
    drafted = int(usage.get("draft_tokens") or 0)
    accepted = int(usage.get("draft_tokens_accepted") or 0)
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "prefilled_tokens": prefilled,
        "completion_tokens": ct,
        "client_ttft_s": round(ttft, 3),
        "client_total_s": round(t_end - t0, 3),
        "client_pp_tok_s": round(pt / ttft, 1) if ttft > 0 else None,
        "client_tg_tok_s": round((ct - 1) / dec_span, 2) if dec_span and ct > 1 else None,
        "server_ttft_ms": round(float(g.get("ttft_ms") or 0.0), 1),
        "server_queue_ms": round(float(g.get("queue_ms") or 0.0), 1),
        "server_prefill_ms": round(prefill_ms, 1),
        "server_pp_tok_s": round(prefilled / (prefill_ms / 1e3), 1) if prefill_ms > 0 else None,
        "server_tg_tok_s": round(float(usage.get("completion_tokens_per_second") or 0.0), 2),
        "server_decode_ms": round(float(g.get("decode_ms") or 0.0), 1),
        "draft_accept_pct": round(100.0 * accepted / drafted, 1) if drafted else None,
        "exec_width": g.get("physical_execution_width"),
        "plan": g.get("execution_plan"),
        "cache_hit": bool(g.get("cache_hit")),
        "cache_miss_reason": g.get("cache_miss_reason"),
        "finish": finish,
        "sha256": hashlib.sha256(out.encode()).hexdigest()[:16],
        "preview": out[:100].replace("\n", "\\n"),
        "tail": out[-80:].replace("\n", "\\n"),
    }


def parse_k(s: str) -> int:
    s = s.strip().lower()
    return int(float(s[:-1]) * 1024) if s.endswith("k") else int(s)


def fmt_row(tag: str, r: dict[str, Any], tel: dict[str, Any]) -> str:
    return (
        f"  {tag:18s} pt={r['prompt_tokens']:7d} cached={r['cached_tokens']:7d} out={r['completion_tokens']:4d} | "
        f"TTFT {r['client_ttft_s']:8.3f}s | pp {r['server_pp_tok_s'] or 0:8.1f} t/s (client {r['client_pp_tok_s'] or 0:8.1f}) | "
        f"tg {r['client_tg_tok_s'] or 0:7.2f} t/s (srv {r['server_tg_tok_s']:7.2f}) | acc {r['draft_accept_pct']}% | "
        f"sclk {tel.get('sclk_median_mhz')} ppt {tel.get('ppt_median_w')}W T {tel.get('temp_max_c')}C cs {tel.get('compact_stall_delta')}"
    )


def mem_snapshot() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemAvailable", "SwapFree", "MemFree"):
            out[k + "_mib"] = int(v.split()[0]) // 1024
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--label", default="ctx_sweep")
    ap.add_argument("--regimes", default="code,prose,lists")
    ap.add_argument("--short-repeats", type=int, default=3)
    ap.add_argument("--short-tokens", type=int, default=512)
    ap.add_argument("--depths", default="1k,2k,4k,8k,16k,32k,64k,96k,128k,160k,200k")
    ap.add_argument("--depth-tokens", type=int, default=320, help="max_tokens generated at each depth")
    ap.add_argument("--corpus-root", default=str(SCRIPT_DIR.parent / "gufo"),
                    help="any large source tree; its .cpp/.h/.c/.py/.md files become the filler text")
    ap.add_argument("--corpus-dirs", default="", help="comma-separated subfolders of --corpus-root (default: all of it)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--skip-short", action="store_true")
    ap.add_argument("--min-mem-mib", type=int, default=4096, help="abort the sweep if MemAvailable drops below this")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    depths = [parse_k(d) for d in args.depths.split(",") if d.strip()]
    run_id = f"{args.label}-{int(time.time())}"
    out_path = args.out or SCRIPT_DIR.parent / "results" / f"{args.label}.json"

    with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=15) as resp:
        mdata = json.loads(resp.read().decode())["data"][0]
    model = mdata["id"]
    try:
        with urllib.request.urlopen(server_root(args.base_url) + "/props", timeout=15) as resp:
            props = json.loads(resp.read().decode())
    except Exception:  # noqa: BLE001
        props = {}

    report: dict[str, Any] = {
        "label": args.label,
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": model,
        "model_path": props.get("model_path"),
        "build": props.get("build_info"),
        "n_ctx": mdata.get("context_length"),
        "slots": props.get("total_slots"),
        "settings": {"temperature": 0.0, "thinking": False, "short_tokens": args.short_tokens, "depth_tokens": args.depth_tokens},
        "mem_start": mem_snapshot(),
        "short": {},
        "depth": [],
    }

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"=== {run_id} | {model} | {props.get('model_path')} | ctx={mdata.get('context_length')} ===", flush=True)
    print("Tokenizing filler corpus...", flush=True)
    corpus_dirs = [d.strip() for d in args.corpus_dirs.split(",") if d.strip()]
    report["corpus"] = {"root": Path(args.corpus_root).name, "dirs": corpus_dirs}
    corpus = Corpus(args.base_url, Path(args.corpus_root), corpus_dirs, Path.home() / ".cache" / "bench_ctx_corpus_tokens.json")
    print(f"  {len(corpus.docs)} files, {corpus.total_tokens:,} tokens available", flush=True)
    if corpus.total_tokens < max(depths):
        print("ERROR: corpus too small for max depth", file=sys.stderr)
        return 1

    # Template overhead (chat template + task suffix) measured from one real request.
    probe_task = make_prompt("", "probe", REGIMES["code"])
    print("Warmup (short + ~4k to fault cache pages and settle clocks)...", flush=True)
    w = stream_chat(args.base_url, model, probe_task, 64, args.timeout)
    overhead = w["prompt_tokens"] - count_tokens(args.base_url, probe_task)
    stream_chat(args.base_url, model, make_prompt(corpus.build(4000, "warm-" + run_id), "warm-" + run_id, REGIMES["prose"]), 64, args.timeout)
    report["template_overhead_tokens"] = overhead

    if not args.skip_short:
        print(f"\n--- Short-context decode ({args.short_repeats}x, max_tokens={args.short_tokens}) ---", flush=True)
        for name in regimes:
            runs = []
            for rep in range(args.short_repeats):
                tel = TelemetrySampler()
                tel.start()
                # salt each repeat so the prefix cache cannot short-circuit anything
                r = stream_chat(args.base_url, model, f"[run {run_id}-{name}-{rep}] {REGIMES[name]}", args.short_tokens, args.timeout)
                r["telemetry"] = tel.stop()
                runs.append(r)
                print(fmt_row(f"{name} #{rep + 1}", r, r["telemetry"]), flush=True)
            report["short"][name] = {
                "median_tg_tok_s": statistics.median(x["client_tg_tok_s"] for x in runs),
                "median_server_tg_tok_s": statistics.median(x["server_tg_tok_s"] for x in runs),
                "median_ttft_s": statistics.median(x["client_ttft_s"] for x in runs),
                "median_accept_pct": statistics.median(x["draft_accept_pct"] or 0 for x in runs),
                "runs": runs,
            }
            save()

    print(f"\n--- Depth sweep (max_tokens={args.depth_tokens}); first regime per depth = cold prefill ---", flush=True)
    for d in depths:
        salt = f"{run_id}-d{d}"
        # Reserve room for the template, the wrapper text and the task.
        wrapper = count_tokens(args.base_url, make_prompt("", salt, REGIMES["code"]))
        filler = corpus.build(d - overhead - wrapper, salt)
        entry: dict[str, Any] = {"target_tokens": d, "mem_before": mem_snapshot(), "runs": {}}
        print(f" depth {d // 1024}k ({d:,} tokens target)  MemAvailable={entry['mem_before']['MemAvailable_mib']} MiB", flush=True)
        if entry["mem_before"]["MemAvailable_mib"] < args.min_mem_mib:
            print(f"  ABORT: MemAvailable below {args.min_mem_mib} MiB, stopping sweep to protect the host", flush=True)
            entry["aborted"] = "low_memory"
            report["depth"].append(entry)
            break
        for i, name in enumerate(regimes):
            tel = TelemetrySampler()
            tel.start()
            try:
                r = stream_chat(args.base_url, model, make_prompt(filler, salt, REGIMES[name]), args.depth_tokens, args.timeout)
            except Exception as e:  # noqa: BLE001
                tel.stop()
                print(f"  {name}: FAILED {e!r}", flush=True)
                entry["runs"][name] = {"error": repr(e)}
                continue
            r["telemetry"] = tel.stop()
            r["role"] = "cold" if i == 0 else "shared-context"
            entry["runs"][name] = r
            print(fmt_row(f"{name} ({r['role']})", r, r["telemetry"]), flush=True)
        entry["mem_after"] = mem_snapshot()
        report["depth"].append(entry)
        save()

    report["mem_end"] = mem_snapshot()
    save()
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
