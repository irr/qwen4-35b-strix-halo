#!/usr/bin/env python3
"""Concurrency benchmark (C1..C8) for a running gufo server, per kind of output.

N users fire at the same instant (thread barrier), each with a salted prompt so
nothing is shared through the prefix cache. Reports per-user TTFT and decode
tok/s plus aggregate throughput (total generated tokens / wall time).
Users beyond the server's --sessions count queue; queue_ms shows that.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from telemetry import TelemetrySampler  # noqa: E402
from bench_ctx import REGIMES, mem_snapshot, server_root, stream_chat  # noqa: E402


def run_batch(base_url: str, model: str, n: int, regime: str, max_tokens: int, tag: str) -> dict:
    barrier = threading.Barrier(n)
    results: list[dict | None] = [None] * n
    errors: list[str] = []

    def worker(i: int) -> None:
        prompt = f"[user {i + 1} {tag}] {REGIMES[regime]}"
        barrier.wait()
        try:
            r = stream_chat(base_url, model, prompt, max_tokens, 1800.0)
            r["end_t"] = time.perf_counter()
            results[i] = r
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in results if r]
    total = sum(r["completion_tokens"] for r in ok)
    tg = [r["client_tg_tok_s"] for r in ok if r["client_tg_tok_s"]]
    ttft = [r["client_ttft_s"] for r in ok]
    return {
        "users": n,
        "regime": regime,
        "errors": errors,
        "wall_s": round(wall, 3),
        "total_tokens": total,
        "agg_tok_s": round(total / wall, 1),
        "sum_user_tg_tok_s": round(sum(tg), 1),
        "mean_user_tg_tok_s": round(statistics.mean(tg), 1) if tg else None,
        "min_user_tg_tok_s": round(min(tg), 1) if tg else None,
        "mean_ttft_s": round(statistics.mean(ttft), 3) if ttft else None,
        "max_ttft_s": round(max(ttft), 3) if ttft else None,
        "max_queue_ms": max((r["server_queue_ms"] for r in ok), default=None),
        "exec_widths": sorted({r.get("exec_width") for r in ok if r.get("exec_width") is not None}),
        "plans": sorted({r.get("plan") for r in ok if r.get("plan")}),
        "mean_accept_pct": round(statistics.mean(r["draft_accept_pct"] or 0 for r in ok), 1) if ok else None,
        "runs": ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--label", default="conc")
    ap.add_argument("--users", default="1,2,3,4,6,8")
    ap.add_argument("--regimes", default="code,prose,lists")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or SCRIPT_DIR.parent / "results" / f"{args.label}.json"

    with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=15) as resp:
        model = json.loads(resp.read().decode())["data"][0]["id"]
    with urllib.request.urlopen(server_root(args.base_url) + "/props", timeout=15) as resp:
        props = json.loads(resp.read().decode())
    run_id = f"{args.label}-{int(time.time())}"
    report = {
        "label": args.label, "run_id": run_id, "model": model, "model_path": props.get("model_path"),
        "slots": props.get("total_slots"), "max_tokens": args.max_tokens, "mem_start": mem_snapshot(), "batches": [],
    }
    print(f"=== {run_id} | {props.get('model_path')} | server slots={props.get('total_slots')} ===", flush=True)
    stream_chat(args.base_url, model, f"[warm {run_id}] {REGIMES['prose']}", 64, 600)
    for regime in [r.strip() for r in args.regimes.split(",") if r.strip()]:
        for n in [int(x) for x in args.users.split(",") if x.strip()]:
            tel = TelemetrySampler()
            tel.start()
            b = run_batch(args.base_url, model, n, regime, args.max_tokens, f"{run_id}-{regime}-{n}")
            b["telemetry"] = tel.stop()
            report["batches"].append(b)
            out.write_text(json.dumps(report, indent=2) + "\n")
            tl = b["telemetry"]
            print(
                f"  C{n} {regime:5s} | agg {b['agg_tok_s']:6.1f} t/s | per-user mean {b['mean_user_tg_tok_s']} min {b['min_user_tg_tok_s']} t/s | "
                f"TTFT mean {b['mean_ttft_s']}s max {b['max_ttft_s']}s | queue_max {b['max_queue_ms']}ms | width {b['exec_widths']} {b['plans']} | "
                f"acc {b['mean_accept_pct']}% | sclk {tl.get('sclk_median_mhz')} ppt {tl.get('ppt_median_w')}W | err {len(b['errors'])}",
                flush=True,
            )
    print(f"Saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
