# Qwen4-35B-A3B on Strix Halo (gfx1151)

Patched [gufo](https://github.com/gufo-org/gufo) build and scripts for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on AMD Strix Halo: **200 tok/s** lists, **136** code, **84** prose (1 user; stock gufo 0.40.0 is ~54), **~300 tok/s** across 4 users, and **~2,500 tok/s** prefill up to 128k. Defaults to 262k context; native model limit is 1M.

Tested on Ryzen AI Max+ 395 / Radeon 8060S (128 GB LPDDR5X, 16 GB BIOS carve-out), Ubuntu 26.04 (kernel 7.0, `amdgpu.cwsr_enable=0 amdgpu.gttsize=131072 ttm.pages_limit=33554432`), `balanced` power profile (~85 W). `performance` mode is untested.

## Quick start

Requires a 128 GB Strix Halo machine, Docker, ~80 GB disk, `git`, `g++`, `cmake`, Python 3 (`numpy`, `pyyaml`, `tqdm`), and `hf` CLI.

```bash
# 1. build patched gufo in Docker (first run pulls ~4.5 GB Nix/ROCm toolchain, ~5 min build)
./build.sh
# 2. download Unsloth's UD-Q4_K_XL GGUF (36 GB)
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 85a51187d937d87d799be9a10fa30732ee31432c \
    --include 'UD-Q4_K_XL/*' --local-dir ~/models/qwen4
# 3. convert the 120 routed-expert tensors to I4R128 (~1 min, writes 31.5 GB file)
g++ -O3 -march=native -std=c++20 -pthread tools/gguf_to_i4r128.cpp -o tools/gguf_to_i4r128
tools/gguf_to_i4r128 ~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf ~/models/qwen4/UD-Q4_K_XL/*.gguf
# 4. convert RadixArk's DFlash2 drafter to Q4_K_M GGUF (240 MB)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
tools/make_drafter.sh ~/models/Qwen4-35B-A3B-Dflash2 \
    ~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ~/models/qwen4
# 5. serve on port 8000 (~90 s startup)
MODEL=~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf \
DRAFT=~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf ./run.sh
# 6. test
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Thinking is on by default (`"enable_thinking": false` per request, or `./run.sh --think off`).

## Options

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | (required) | model GGUF (converted I4R128 file, or first shard of an unconverted GGUF) |
| `DRAFT` | (required for `dflash2`) | DFlash2 drafter GGUF |
| `SPEC` | `dflash2` | `dflash2`, `mtp` (with `MTP` set), or `off` (`mtp`/`off` unmeasured here) |
| `MMPROJ` | (auto) | optional `mmproj-BF16.gguf` vision projector; auto-loaded if placed next to `MODEL` |
| `PORT` / `BIND` | `8000` / `127.0.0.1` | listen address (no API key; only bind `0.0.0.0` on a trusted network) |
| `SESSIONS` | `4` | concurrent slots (extra requests queue) |
| `LEN` | `262144` | context per session; native limit is `1048576` (e.g. `LEN=1048576 SESSIONS=1`, untested past 200k) |
| `DF_BASE` / `DF_ROW` | `0.95` / `0.50` | DFlash2 verify width scaling (`1.0`/`1.0` for unconverted GGUF; `0.85`/`0.45` for Q4_K_M-I4R128) |
| `GUFO_DIR` / `NAME` | `./gufo` / `qwen4-strix-halo` | gufo checkout path / Docker container name |
| `DETACH` | `0` | `1` runs in background with `--restart unless-stopped` |

Extra args are forwarded to `gufo serve llm`.

**Quant alternatives:**
- **Default (`UD-Q4_K_XL` -> `I4R128`, 31.5 GB):** routed experts re-encoded to 4.125-bit `I4R128`; attention/SSM/shared experts (`Q8_0`), output head (`Q6_K`), and the 11.5 GB NVMe n-gram table (`IQ4_NL`) stay untouched.
- **No double-quant (`Q8_0` -> `I4R128`, ~42.5 GB):** download `--include 'Q8_0/*'` (60 GB) instead of `UD-Q4_K_XL` and run the same `gguf_to_i4r128` step. Quantizes routed experts directly from `Q8_0` and keeps head/embeddings/NVMe n-gram table at `Q8_0` (~same speed, +11 GB on disk).
- **Untouched official GGUF:** skip step 3 and pass `UD-Q4_K_XL-00001-of-00002.gguf` as `MODEL` with `DF_BASE=1.0 DF_ROW=1.0` (~15% slower single-user).

**Vision (optional):** download `mmproj-BF16.gguf` (903 MB) into `~/models/qwen4` (`hf download unsloth/Qwen4-35B-A3B-GGUF --revision 85a51187d937d87d799be9a10fa30732ee31432c --include 'mmproj-BF16.gguf' --local-dir ~/models/qwen4`). Auto-loads next to `MODEL` or pass `MMPROJ=...`. Smoke-tested 3/3 via OpenAI `image_url` (OCR + shape counting at 640x480: 0.35 s TTFT; 1280x720 bar chart: 1.16 s TTFT; 114-129 tok/s decode with DFlash2).

## Benchmarks

5 Dec 2026, `balanced` (~85 W), thinking off, temp 0. Raw JSON in `results/` (`tools/bench_ctx.py`, `tools/bench_conc.py`).

**vs stock gufo 0.40.0** (untouched `UD-Q4_K_XL`, no patches)

| | gufo 0.40.0 | **This recipe** |
|---|---:|---:|
| 1 user: lists / code / prose (512 tok, med of 3) | 53 / 54 / 54 | **200 / 136 / 84** |
| 4 users, code total | 114 | **198** |
| Prefill ~4k / ~16k / ~64k (tok/s) | 2,818 / 2,635 / 2,524 | 2,533 / 2,606 / 2,499 |
| Decode after ~64k context (tok/s) | 48 | **78-199** |

**Concurrency** (total tok/s across all users, 384 tok each, `SESSIONS=4`)

| Users | Lists | Code | Prose | Mean TTFT | Worst TTFT |
|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 115 | 80 | 0.31 s | 0.31 s |
| 2 | 245 | 153 | 106 | 0.28 s | 0.28 s |
| 3 | 282 | 166 | 122 | 0.38 s | 0.47 s |
| 4 | 298 | 198 | 138 | 0.44 s | 0.74 s |
| 6 | 277 | 177 | 125 | 4.0 s | 11.6 s |
| 8 | 301 | 187 | 132 | 6.2 s | 12.6 s |

Users 5-8 queue behind the 4 slots (`SESSIONS=8` untested).

**Context depth** (real source files, cold prefill, cached resend with a new question, 320-tok decode)

| Context | Prefill tok/s | Cold TTFT | Resend TTFT (resumed) | Decode: lists / code / prose |
|---:|---:|---:|---:|---:|
| 1k | 2,330 | 0.46 s | — | 187 / 132 / 78 |
| 4k | 2,533 | 1.6 s | 0.85 s (2k) | 204 / 121 / 77 |
| 8k | 2,545 | 3.3 s | 0.89 s (6k) | 193 / 118 / 78 |
| 16k | 2,606 | 6.4 s | 1.8 s (12k) | 201 / 128 / 79 |
| 32k | 2,575 | 12.9 s | 0.21 s (32k) | 206 / 111 / 80 |
| 64k | 2,499 | 26.3 s | 6.9 s (49k) | 199 / 128 / 78 |
| 96k | 2,456 | 40.2 s | 0.28 s (98k) | 204 / 123 / 85 |
| 128k | 2,388 | 54.8 s | 0.91 s (129k) | 204 / 123 / 84 |
| 160k | 2,345 | 70.0 s | 19.6 s (123k) | 162 / 99 / 80 |
| 200k | 2,241 | 93.4 s | 1.27 s (203k) | 206 / 106 / 77 |

gufo checkpoints every 40,960 tokens plus prompt end (RAM cache, up to 32 GiB). Changing the question after the same files resumes from the nearest boundary; a multi-turn follow-up at 164k hit the end checkpoint in **0.14 s** (34 new tokens).

## Quality

Compared untouched official `UD-Q4_K_XL` against `UD-Q4_K_XL-I4R128` on the same patched build + DFlash2 (greedy, thinking off):

- **`gufo eval --greedy --questions 30`** (GPQA Diamond, SuperGPQA, AIME 2025): **24/30 (80%)** on both (`UD-Q4_K_XL`: 9/10 GPQA, 8/10 SuperGPQA, 7/10 AIME, median 111 tok/s; `I4R128`: 9/10 GPQA, 7/10 SuperGPQA, 8/10 AIME, median 128 tok/s).
- **Logprob drift** (280 positions, prose + Python): **92.5%** top-1 agreement (**99.3%** top-5), mean NLL `0.8470` -> `0.8511` (**+0.41% PPL**, approx top-20 KL `0.046`).
- **DFlash2 is lossless** (target model verifies every drafted token; greedy outputs match AR byte-for-byte).
- **`tools/eval_quality.py`:** 2/2 Python hidden-test tasks, 4k needle recalled, 5/6 math (1 ambiguous prompt), 4-user batch outputs identical to each other.

## What's in the patch

`patches/gufo-strix-halo.diff` applies to gufo commit `c4724bfc` (4 Dec 2026, 69 files):

- **Open gufo PRs:** DFlash2 drafter + converter (#1660, mminggmmingg), I4R128 rotated experts (#1608, doctorjei), Q8_0 HC mixers (#1631, mminggmmingg), OS page cache for the NVMe n-gram table (#1671, doctorjei), BF16 PLE dense GEMM (#1674, Chr1s28; merged upstream).
- **Added here:** Qwen4 I4R128 wiring + 32-row C4 expert batching, native Q4_K/Q6_K routed-down and pipelined dense/WMMA kernels, wave32 Q5_K MoE, and `GUFO_DFLASH2_{BASE,ROW}_SCALE` knobs.
- **`tools/gguf_to_i4r128.cpp`:** multi-threaded `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` -> `I4R128` converter for the 120 routed-expert tensors (with built-in cosine self-test >= 0.994).

## Credits & licence

- [gufo](https://github.com/gufo-org/gufo) and PR authors: mminggmmingg (#1660, #1631), doctorjei (#1608, #1671), Chr1s28 (#1674).
- [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (GGUFs) and [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash2 drafter; no licence listed, not bundled).
- MIT (`LICENSE`). `patches/gufo-strix-halo.diff` modifies gufo (MIT, see `NOTICE`). Qwen4-35B-A3B weights are Apache-2.0.
