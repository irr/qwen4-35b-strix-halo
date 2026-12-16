# Qwen4-35B-A3B on Strix Halo (gfx1151)

Patched [gufo](https://github.com/gufo-org/gufo) build and scripts for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and its [Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) derivative on AMD Strix Halo (`UD-Q4_K_XL`/`Q8_0` -> `I4R128` + RadixArk DFlash2). `start.sh` serves Swift-Qwen4-35B-A3B by default, the original model with `--base` or `--base-q4`, and OS-Software's Swift-Qwen4-35B-A3B-Uncensored-Heretic with `--uncensored`. At ~135 W on the original model's `--base-q4` recipe: **213 tok/s** lists, **140** code, **84** prose (1 user; stock gufo 0.40.0 is ~54), **329 tok/s** across 4 users, and **3,310 tok/s** prefill (`pp8192`; **2,866 tok/s** at 128k). Defaults to the model's native 1M context; `--256k` lowers it to 262144.

Tested on Ryzen AI Max+ 395 / Radeon 8060S (128 GB LPDDR5X, 16 GB BIOS carve-out), Ubuntu 26.04 (kernel 7.0, `amdgpu.cwsr_enable=0 amdgpu.gttsize=131072 ttm.pages_limit=33554432`), in both `balanced` (85 W sustained) and `performance` (~135 W sustained) power modes.

## Benchmarks

5 Dec 2026, thinking off, temp 0 (`gufo eval` runs with thinking on). Raw JSON in `results/` (`tools/bench_conc.py`, `tools/bench_ctx.py`, `tools/eval_quality.py`). All numbers in this section are for the original model on the `--base-q4` recipe (`UD-Q4_K_XL` -> `I4R128`); the default Swift and `--uncensored` recipes are not benchmarked.

**Summary (85 W vs ~135 W vs stock gufo 0.40.0)**

| Metric | Stock gufo 0.40.0 (85 W) | Patched (85 W) | **Patched (~135 W)** |
|---|---:|---:|---:|
| `gufo bench` `pp2048` / `pp8192` (tok/s) | - | 2,802 / 2,998 | **3,163 / 3,310** |
| `gufo bench` `tg128` prose (tok/s) | - | 79.1 | **83.8** |
| 1 user decode: lists / code / prose (tok/s) | 53 / 54 / 54 | 213 / 136 / 77 | **213 / 140 / 84** |
| 4 users total: lists / code / prose (tok/s) | - / 114 / 114 | 293 / 187 / 135 | **329 / 200 / 148** |
| Real-world prefill 16k / 64k / 128k (tok/s) | 2,635 / 2,524 / - | 2,630 / 2,703 / 2,623 | **2,937 / 3,005 / 2,866** |
| Decode after 64k context (tok/s) | 48 | 84-199 | **77-201** |
| `gufo eval` 30-Q reasoning median (score) | - | - | **146.1 tok/s (25/30)** |

**Concurrency** (`SESSIONS=4`, 384 tok/user; end-to-end total tok/s with per-user decode in parentheses)

| Users | Mode | Lists | Code | Prose | Mean TTFT | Worst TTFT |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 85 W | 195 (213/u) | 130 (136/u) | 74 (77/u) | 0.16 s | 0.17 s |
| 1 | ~135 W | **199 (213/u)** | **133 (140/u)** | **82 (84/u)** | **0.14 s** | **0.14 s** |
| 2 | 85 W | 250 (138/u) | 146 (77/u) | 108 (56/u) | 0.29 s | 0.31 s |
| 2 | ~135 W | **263 (145/u)** | **150 (80/u)** | **112 (59/u)** | **0.26 s** | **0.27 s** |
| 3 | 85 W | 271 (98/u) | 168 (61/u) | 124 (45/u) | 0.34 s | 0.45 s |
| 3 | ~135 W | **307 (111/u)** | **188 (67/u)** | **133 (47/u)** | **0.31 s** | **0.41 s** |
| 4 | 85 W | 293 (81/u) | 187 (51/u) | 135 (37/u) | 0.47 s | 0.84 s |
| 4 | ~135 W | **329 (90/u)** | **200 (54/u)** | **148 (39/u)** | **0.40 s** | 0.85 s |

**Context depth** (real source files, cold prefill, cached resend with a new question, 320-tok decode)

| Context | Mode | Prefill tok/s | Cold TTFT | Resend TTFT (cached) | Decode: lists / code / prose |
|---:|---|---:|---:|---:|---:|
| 16k | 85 W | 2,630 | 6.3 s | 1.6 s (12k) | 178 / 117 / 76 |
| 16k | ~135 W | **2,937** | **5.5 s** | **0.71 s (13k)** | **211 / 115 / 92** |
| 32k | 85 W | 2,673 | 12.3 s | 0.96 s (30k) | 196 / 122 / 85 |
| 32k | ~135 W | **3,065** | **10.7 s** | 3.0 s (24k) | **206 / 136 / 91** |
| 64k | 85 W | 2,703 | 24.3 s | 6.6 s (48k) | 199 / 119 / 84 |
| 64k | ~135 W | **3,005** | **21.8 s** | **5.9 s (48k)** | **201 / 134 / 77** |
| 128k | 85 W | 2,623 | 50.1 s | 13.5 s (96k) | 188 / 123 / 86 |
| 128k | ~135 W | **2,866** | **45.8 s** | **12.3 s (96k)** | **195 / 128 / 78** |

gufo checkpoints prompt state in RAM (up to 32 GiB); changing the question after the same files resumes from the nearest checkpoint boundary.

## Quick start

Requires a 128 GB Strix Halo machine, Docker, roughly 120 GiB free disk for the default recipe and for `--base` (~80 GiB with `--base-q4` or `--uncensored`), `git`, `g++`, `cmake`, Python 3 (`numpy`), and [`uv`](https://docs.astral.sh/uv/). Downloads go through `uvx --from huggingface_hub hf`, so no separate `hf` install is needed.

```bash
./start.sh              # default: Swift-Qwen4-35B-A3B, Q8_0 -> I4R128 (see "Swift-Qwen4-35B-A3B" below)
./start.sh --base       # the original Qwen4-35B-A3B, Q8_0 -> I4R128
./start.sh --base-q4    # the original Qwen4-35B-A3B, UD-Q4_K_XL -> I4R128 (smaller download and output)
./start.sh --uncensored # OS-Software's Swift-Qwen4-35B-A3B-Uncensored-Heretic, UD-Q4_K_XL -> I4R128
./start.sh --256k       # 262144-token context instead of the default 1048576
./start.sh --help       # the flags and environment variables start.sh itself reads
```

`start.sh` is the idempotent one-command setup and launcher. By default it applies the no-double-quant `Q8_0` -> `I4R128` recipe to ukisai's `Swift-Qwen4-35B-A3B` derivative and serves it as `Swift-Qwen4-35B-A3B`. `--base` applies the same recipe to the original model from Unsloth's `Q8_0` source instead, and `--base-q4` to the original model from Unsloth's `UD-Q4_K_XL` source; both are served as `Qwen4-35B-A3B`. `--uncensored` applies the `UD-Q4_K_XL` -> `I4R128` recipe to OS-Software's `Swift-Qwen4-35B-A3B-Uncensored-Heretic` derivative and serves it as `Swift-Qwen4-35B-A3B-Uncensored-Heretic`. The recipe flags cannot be combined. Either way every model artifact stays under `./models` (gitignored). On a cold machine it runs the whole pipeline below; on later runs it skips finished work.

### What it does

1. **Build** — runs `./build.sh` unless `gufo/build/strix-halo/gufo` already exists. The first build pulls ~4.5 GB of Nix/ROCm toolchain and takes ~5 minutes.
2. **Download** — fetches ukisai's Swift `Q8_0` GGUF shards (~60 GB) from the pinned revision (Unsloth's `Q8_0` shards, ~60 GB, with `--base`; Unsloth's `UD-Q4_K_XL` shards, ~36 GB, with `--base-q4`; OS-Software's `Swift-Qwen4-35B-A3B-Uncensored-Heretic` `UD-Q4_K_XL` shards, ~36 GB, with `--uncensored`).
3. **Convert** — compiles `tools/gguf_to_i4r128` and rewrites the 120 routed-expert tensors as `I4R128` (~1 minute, ~42.5 GB output; ~31.5 GB with `--base-q4` or `--uncensored`). Non-expert weights stay at the source quantization.
4. **Drafter** — downloads RadixArk's DFlash2 checkpoint and runs `tools/make_drafter.sh` to make the `Q4_K_M` drafter (~240 MB), using the first selected source shard as its tokenizer source.
5. **Vision** — downloads `mmproj-BF16.gguf` (~903 MB) into `./models/swift` for the default recipe, `./models` for `--base` and `--base-q4`, or `mmproj-Qwen4-35B-A3B-BF16.gguf` (~903 MB, same weights) into `./models/swift-uncensored` for `--uncensored`, so vision is enabled.
6. **Serve** — calls `./run.sh` with `MODEL`, `DRAFT`, and `MMPROJ`, names the server with `--served-model-name` (`Swift-Qwen4-35B-A3B` for the default recipe, `Qwen4-35B-A3B` for `--base` and `--base-q4`, `Swift-Qwen4-35B-A3B-Uncensored-Heretic` for `--uncensored`), waits for `GET /ready`, then sends the haiku smoke test through `/v1/chat/completions`.

### Model files

| Path | Size | Role |
|---|---:|---|
| `models/Q8_0/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf` | ~60 GB | downloaded source (`--base`) |
| `models/Qwen4-35B-A3B-Q8_0-I4R128.gguf` | ~42.5 GB | converted target model (`--base`) |
| `models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | ~36 GB | downloaded source (`--base-q4`) |
| `models/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf` | ~31.5 GB | converted target model (`--base-q4`) |
| `models/swift/Q8_0/Swift-Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf` | ~60 GB | downloaded source (default) |
| `models/swift/Swift-Qwen4-35B-A3B-Q8_0-I4R128.gguf` | ~42.5 GB | converted target model (default) |
| `models/swift/mmproj-BF16.gguf` | ~903 MB | vision projector (default) |
| `models/swift-uncensored/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | ~36 GB | downloaded source (`--uncensored`) |
| `models/swift-uncensored/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-I4R128.gguf` | ~31.5 GB | converted target model (`--uncensored`) |
| `models/swift-uncensored/mmproj-Qwen4-35B-A3B-BF16.gguf` | ~903 MB | vision projector (`--uncensored`) |
| `models/Qwen4-35B-A3B-Dflash2/` | ~750 MB | RadixArk drafter checkpoint |
| `models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | ~240 MB | converted DFlash2 drafter |
| `models/mmproj-BF16.gguf` | ~903 MB | vision projector (`--base`, `--base-q4`) |

The caches of the four recipes can coexist; `start.sh` downloads and converts only what the selected recipe needs.

### Re-running and overrides

`start.sh` is idempotent:

- The build is skipped when the binary exists (`FORCE_BUILD=1` re-runs it).
- `hf download` resumes incomplete files and skips complete ones.
- The I4R128 converter writes `*.partial` and renames the output only on success.
- The drafter is built in a staging directory and moved into place.
- A running container serving the selected model at the selected context, or an already-healthy matching `/ready` endpoint, is reused; a container left over from another recipe or another context is recreated.
- On a completed setup, it starts or reuses the server and only repeats the smoke test (`NO_TEST=1` skips it).

```bash
./start.sh                       # foreground default recipe (Swift-Qwen4-35B-A3B); Ctrl-C stops the server
./start.sh --base                # foreground recipe with the original model, Q8_0 source
./start.sh --base-q4             # foreground recipe with the original model, UD-Q4_K_XL source
./start.sh --uncensored          # foreground recipe with OS-Software's Swift Heretic model, UD-Q4_K_XL source
./start.sh --uncensored --reasoning-effort xhigh  # upstream Swift's benchmarked thinking effort
./start.sh --base-q4 --think off # the recipe flag is consumed by start.sh; extra args go to gufo
./start.sh --256k                # 262144-token context instead of the default 1048576
DETACH=1 ./start.sh --base-q4    # start that recipe detached and return after the test
PORT=8080 BIND=127.0.0.1 ./start.sh
MODELS=/mnt/fast/models ./start.sh --base-q4
```

The defaults are `BIND=0.0.0.0` and `DETACH=0`. The API has no authentication, so only bind `0.0.0.0` on a trusted network.

To test a manually started server:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

`Qwen4-35B-A3B` is the model ID of the `--base` and `--base-q4` recipes. The default (`--swift`) server uses `Swift-Qwen4-35B-A3B` instead and answers 404 `model_not_found` to `Qwen4-35B-A3B`; `--uncensored` uses `Swift-Qwen4-35B-A3B-Uncensored-Heretic`.

Thinking is on by default (`"enable_thinking": false` per request, or `./run.sh --think off`).

## Options

`start.sh` sets these defaults; the same names work with `run.sh`, whose only differences are called out below. `./start.sh --help` prints the flags and variables that `start.sh` itself reads.

| Variable / flag | Default | Meaning |
|---|---|---|
| `--swift` | on (the default) | use the `Swift-Qwen4-35B-A3B` `Q8_0` -> `I4R128` recipe; overrides `MODEL` (`start.sh` only) |
| `--base` | off | use the original model's `Q8_0` -> `I4R128` recipe; overrides `MODEL` (`start.sh` only) |
| `--base-q4` | off | use the original model's `UD-Q4_K_XL` -> `I4R128` recipe; overrides `MODEL` (`start.sh` only) |
| `--uncensored` | off | use OS-Software's `Swift-Qwen4-35B-A3B-Uncensored-Heretic` from its `UD-Q4_K_XL` source -> `I4R128`; overrides `MODEL` (`start.sh` only) |
| `-h` / `--help` | | print the flags and environment variables `start.sh` itself reads, then exit (`start.sh` only) |
| `--1M` | on (the default) | context of `1048576` tokens per session, the model's native limit; overrides `LEN` (`start.sh` only) |
| `--256k` | off | context of `262144` tokens per session; overrides `LEN` (`start.sh` only) |
| `MODELS` | `./models` | directory for downloads and converted artifacts (`start.sh`) |
| `MODEL` | `./models/swift/Swift-Qwen4-35B-A3B-Q8_0-I4R128.gguf` (`./models/Qwen4-35B-A3B-Q8_0-I4R128.gguf` with `--base`, `./models/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf` with `--base-q4`, `./models/swift-uncensored/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-I4R128.gguf` with `--uncensored`) | model GGUF (converted I4R128 file, or first shard of an unconverted GGUF). Without a recipe flag, a `MODEL` you set is served as-is under the name stored in the file; a recipe flag overrides it. Required for `run.sh` |
| `DRAFT` | `./models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`start.sh`); required for `run.sh` | DFlash2 drafter GGUF |
| `MMPROJ` | `./models/swift/mmproj-BF16.gguf` (`./models/mmproj-BF16.gguf` with `--base` or `--base-q4`, `./models/swift-uncensored/mmproj-Qwen4-35B-A3B-BF16.gguf` with `--uncensored`) (`start.sh`); auto next to `MODEL` | vision projector |
| `SPEC` | `dflash2` | `dflash2`, `mtp` (with `MTP` set), or `off` (`mtp`/`off` unmeasured here) |
| `PORT` / `BIND` | `8000` / `0.0.0.0` (`start.sh`; `run.sh` uses `127.0.0.1`) | listen address (no API key; only bind `0.0.0.0` on a trusted network) |
| `SESSIONS` | `4` | concurrent slots (extra requests queue) |
| `LEN` | `1048576` (`start.sh`); `262144` (`run.sh` alone) | context per session; `--1M` and `--256k` override it. The native limit is `1048576`; context past 200k is untested |
| `DF_BASE` / `DF_ROW` | `0.95` / `0.50` | DFlash2 verify width scaling (tuned for `UD-Q4_K_XL-I4R128`; `1.0`/`1.0` for unconverted GGUF, `0.85`/`0.45` for Q4_K_M-I4R128) |
| `GUFO_DIR` / `NAME` | `./gufo` / `qwen4-strix-halo` | gufo checkout path / Docker container name |
| `DETACH` | `0` | `0` stays attached after the smoke test; `1` returns and runs with `--restart unless-stopped` |
| `FORCE_BUILD` | `0` | `1` re-runs `build.sh` even when the binary exists (`start.sh`) |
| `NO_TEST` | `0` | `1` skips the haiku smoke test (`start.sh`) |
| `STARTUP_TIMEOUT` | `900` | seconds to wait for `/ready` (`start.sh`) |
| `HF_REV` | pinned Unsloth revision | revision used by `start.sh` downloads from Unsloth (`--base`, `--base-q4`) |
| `SWIFT_REV` | pinned ukisai revision | revision used by `start.sh` downloads from ukisai (default, `--swift`) |
| `UNCENSORED_REV` | pinned OS-Software revision | revision used by `start.sh` downloads from OS-Software (`--uncensored`) |

Extra args (`--think off`, etc.) are forwarded to `gufo serve llm`. `--swift`, `--base`, `--base-q4`, `--uncensored`, `--1M`, `--256k` and `-h` / `--help` are consumed by `start.sh` and not forwarded; the four recipe flags cannot be combined, and neither can `--1M` and `--256k`. `-q4` and `--q4` were replaced by `--base-q4` and now stop with that message.

**Quant alternatives:**
- **`start.sh` default (`Q8_0` -> `I4R128`, ~42.5 GB):** routed experts are quantized directly from `Q8_0`; attention/SSM/shared experts, head/embeddings, and the NVMe n-gram table stay at `Q8_0`. The default does this on the Swift source; `./start.sh --base` does the same on the original model.
- **`./start.sh --base-q4`, benchmarked (`UD-Q4_K_XL` -> `I4R128`, ~31.5 GB):** routed experts re-encoded to 4.125-bit `I4R128`; attention/SSM/shared experts (`Q8_0`), output head (`Q6_K`), and the 11.5 GB NVMe n-gram table (`IQ4_NL`) stay untouched. This is the configuration behind the benchmark tables above, and `start.sh` downloads and converts it automatically when passed `--base-q4`.
- **`./start.sh --uncensored`:** OS-Software's `Swift-Qwen4-35B-A3B-Uncensored-Heretic` `UD-Q4_K_XL` source (~36 GB) -> `I4R128` (~31.5 GB). Its tensor names, shapes and types match the Unsloth `UD-Q4_K_XL` source used by `--base-q4`; routed experts are converted to `I4R128` and non-expert weights stay at the source quantization. Smoke-tested here; not benchmarked here yet.
- **Untouched official GGUF:** skip the conversion and pass `UD-Q4_K_XL-00001-of-00002.gguf` as `MODEL` with `DF_BASE=1.0 DF_ROW=1.0` (~15% slower single-user).

**Vision:** enabled by `start.sh`, which downloads `mmproj-BF16.gguf` (903 MB) into `./models/swift` for the default recipe, `./models` for `--base` and `--base-q4`, or `mmproj-Qwen4-35B-A3B-BF16.gguf` into `./models/swift-uncensored` for `--uncensored` (all hold the same weights) and passes `MMPROJ`. For a manual setup, place it next to `MODEL` (gufo auto-loads it) or pass `MMPROJ=...`. Smoke-tested 3/3 via OpenAI `image_url` (OCR + shape counting at 640x480: 0.35 s TTFT; 1280x720 bar chart: 1.16 s TTFT; 114-129 tok/s decode with DFlash2).

### Swift-Qwen4-35B-A3B

`./start.sh` serves [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), a reasoning-efficient derivative of Qwen4-35B-A3B, by default; `--swift` spells the same recipe out. It comes from [its GGUF repo](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) at the pinned `SWIFT_REV`. It runs the same `Q8_0` -> `I4R128` conversion (the Swift `Q8_0` shards have the same layout as Unsloth's), downloads the Swift vision projector, and reuses the RadixArk DFlash2 drafter.

- **Model ID:** the server answers to `Swift-Qwen4-35B-A3B`, not `Qwen4-35B-A3B`. The Swift GGUFs carry the generic name `Src`, so `start.sh` passes `--served-model-name Swift-Qwen4-35B-A3B` for this recipe. A `--served-model-name` of your own stays the primary name and this one becomes an alias.
- **Reasoning effort:** upstream trained and benchmarked Swift at `xhigh`. `start.sh` leaves the default effort alone; pass `--reasoning-effort xhigh` for upstream's setting.
- **Other recipes:** the Swift repo has no `UD-Q4_K_XL` source, so Swift has no `--base-q4` counterpart and the recipe flags cannot be combined. Use `--base` or `--base-q4` for the original model, or `--uncensored` for OS-Software's Swift Heretic derivative.
- **Checked here:** `./start.sh`, `./start.sh --base` and `./start.sh --base-q4` each ran the pipeline on this machine through to a passing smoke test. Switching recipes while a server is running replaces the container for the newly selected model.
- **Unmeasured here:** the benchmark and quality numbers above are for the original model. The drafter was trained on it too, so DFlash2 acceptance, and with it decode speed, may be lower on Swift.

### Swift-Qwen4-35B-A3B-Uncensored-Heretic

`./start.sh --uncensored` serves [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) at the pinned `UNCENSORED_REV`, built on `ukisai/Swift-Qwen4-35B-A3B` (`18f70199`). It applies the same `UD-Q4_K_XL` -> `I4R128` recipe as `--base-q4`: the two `UD-Q4_K_XL` shards (~36 GB) are downloaded into `./models/swift-uncensored`, converted to a ~31.5 GB `I4R128` model, and served with the existing DFlash2 drafter and vision projector.

- **Model ID:** `Swift-Qwen4-35B-A3B-Uncensored-Heretic`.
- **Weight edit:** Heretic modifies only 44 dense 2D projection tensors (attention/linear-attention output projections of layers 18–39 and shared-expert down projections of layers 27–39); all 40 routed-expert tensors and all built-in MTP tensors are unchanged. The tensor names, shapes and types of its `UD-Q4_K_XL` shards match Unsloth's `UD-Q4_K_XL` source, so the existing converter handles it unchanged.
- **Reasoning effort:** upstream Swift trained and benchmarked at `xhigh`; pass `--reasoning-effort xhigh` for that setting.
- **Checked here:** `./start.sh --uncensored` downloaded and converted the shards, loaded the model with DFlash2 at 1M context, and passed the smoke test; re-running reused the running server.
- **Upstream-reported quality:** WebUI refusals fell from 207/208 to 3/208 (50/50 to 0/50 with thinking on), MMLU was 81.45% vs 81.70% for Swift (not significant, p=0.126), HumanEval stayed at 91.87%, and KL against Swift `UD-Q4_K_XL` was 0.0443/0.0525 (JA/EN) for these published weights. These are the authors' numbers on their `UD-Q4_K_XL` file, not re-measured here.
- **Warning:** this derivative substantially reduces safety alignment; use it only for research/experimentation where that is appropriate. It is Apache-2.0, like its Swift base.
- **LoRA:** the repository also publishes a 190 MB GGUF LoRA over the same 44 dense tensors, but this project has no runtime LLM LoRA support; `--uncensored` uses the pre-merged `UD-Q4_K_XL` shards and needs no LoRA.

## Quality

- **`gufo eval --greedy --questions 30`** (GPQA Diamond, SuperGPQA, AIME 2025, thinking on): **25/30 (83.3%)** on the final INT8-WMMA `I4R128` build (8/10 GPQA Diamond, 8/10 SuperGPQA, 9/10 AIME 2025, 0 errors, 82,625 tokens at **146.1 tok/s** median / 200.0 tok/s peak at ~135 W), vs **24/30 (80.0%)** on untouched official `UD-Q4_K_XL` (111 tok/s median at 85 W).
- **Logprob drift** (`UD-Q4_K_XL` vs `I4R128`, 280 positions, prose + Python): **92.5%** top-1 agreement (**99.3%** top-5), mean NLL `0.8470` -> `0.8511` (**+0.41% PPL**, approx top-20 KL `0.046`).
- **DFlash2 is lossless** (target model verifies every drafted token; greedy outputs match AR byte-for-byte).
- **`tools/eval_quality.py`:** 4k needle recalled (`OBSIDIAN-FALCON-7492`), 5/6 math (1 ambiguous prompt), 4-user batch outputs identical to each other.

## What's in the patch

`patches/gufo-strix-halo.diff` applies to gufo commit `c4724bfc` (4 Dec 2026, 70 files):

- **Open gufo PRs:** DFlash2 drafter + converter (#1660, mminggmmingg), I4R128 rotated experts (#1608, doctorjei), Q8_0 HC mixers (#1631, mminggmmingg), OS page cache for the NVMe n-gram table (#1671, doctorjei), BF16 PLE dense GEMM (#1674, Chr1s28; merged upstream).
- **Added here:**
  - INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) `I4R128` prefill with per-128-block symmetric `int8` activation quantization after Hadamard rotation, direct F16 rotation (skipping the unused FP32 mix buffer), and coalesced FP16 `down_part` LDS transpose.
  - Decode occupancy and bandwidth tuning for `I4R128` `GateUpKernel`/`DownKernel` (FP16 intermediate storage, lower VGPR pressure for 24-32 waves/CU with zero spills).
  - 32-row C4 batching across `I4R128` experts, multi-wave `Q6_K` output head, and `Q8_0` shared experts; native `Q4_K`/`Q6_K` routed-down and pipelined dense/WMMA kernels; wave32 `Q5_K` MoE; `GUFO_DFLASH2_{BASE,ROW}_SCALE` knobs; register-spill fixes in DFlash2 `Q6_K` and `LaunchAttentionF16`.
- **`tools/gguf_to_i4r128.cpp`:** multi-threaded `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` -> `I4R128` converter for the 120 routed-expert tensors (with built-in cosine self-test >= 0.994).

## Credits & licence

- [gufo](https://github.com/gufo-org/gufo) and PR authors: mminggmmingg (#1660, #1631), doctorjei (#1608, #1671), Chr1s28 (#1674).
- [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (GGUFs), [ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) (Swift GGUFs), [OS-Software](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) (Swift Heretic GGUF) with [Heretic](https://github.com/p-e-w/heretic) by p-e-w, and [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash2 drafter; no licence listed, not bundled).
- MIT (`LICENSE`). `patches/gufo-strix-halo.diff` modifies gufo (MIT, see `NOTICE`). Qwen4-35B-A3B weights are Apache-2.0, and so are the Swift-Qwen4-35B-A3B weights.
