# Qwen4-35B-A3B on Strix Halo (gfx1151)

Patches that make [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) run faster on AMD Strix Halo with
[gufo](https://github.com/gufo-org/gufo), and scripts to build and serve it (262k context by default, up to 1M): 200 tok/s on lists,
136 on code and 84 on prose for one user, up to 300 tok/s in total for 4, and prompts read at about 2,500 tok/s up to 128k.

gufo already runs this model on Strix Halo at about 54 tok/s. This repository builds gufo from a pinned commit with one patch:
five open gufo pull requests (a DFlash2 drafter, I4R128 4-bit experts and three smaller ones) plus kernels tuned for this chip.
The model's experts are re-encoded as I4R128 from Unsloth's UD-Q4_K_XL GGUF; everything else stays as Unsloth published it.

Tested on a Ryzen AI Max+ 395 with a Radeon 8060S (gfx1151, 40 CUs) and 128 GB of LPDDR5X, BIOS carve-out 16 GB, Ubuntu 26.04
(kernel 7.0, `amdgpu.cwsr_enable=0 amdgpu.gttsize=131072 ttm.pages_limit=33554432` so ROCm is stable and the GPU can map all of RAM), **power profile
`balanced`**: the GPU held about 85 W and 2.3-2.8 GHz through every test below. The
`performance` profile should be somewhat faster; that is untested.

## Quick start

You need a 128 GB Strix Halo machine, Docker, about 80 GB of disk for the toolchain, the downloads and the converted model,
and on the host `git`, `g++`, `cmake`, Python 3 with `numpy`, `pyyaml` and `tqdm`, and the Hugging Face CLI (`hf`).

```bash
# 1. build gufo with the patches (inside Docker; the first build fetches gufo's 4.5 GB ROCm toolchain)
./build.sh
# 2. the model: Unsloth's UD-Q4_K_XL GGUF (36 GB)
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 85a51187d937d87d799be9a10fa30732ee31432c \
    --include 'UD-Q4_K_XL/*' --local-dir ~/models/qwen4
# 3. re-encode its experts as I4R128 (about a minute; writes a 31 GB file)
g++ -O3 -march=native -std=c++20 -pthread tools/gguf_to_i4r128.cpp -o tools/gguf_to_i4r128
tools/gguf_to_i4r128 ~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf ~/models/qwen4/UD-Q4_K_XL/*.gguf
# 4. the drafter: RadixArk's DFlash2 checkpoint, converted to a 240 MB GGUF
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
tools/make_drafter.sh ~/models/Qwen4-35B-A3B-Dflash2 \
    ~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ~/models/qwen4
# 5. serve it on port 8000
MODEL=~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf \
DRAFT=~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf ./run.sh
# 6. ask it something
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

The build took 5 minutes here once the toolchain was downloaded; a second run of `build.sh` only relinks. The converted
model and drafter come out byte-identical to the files measured below. The server takes about a minute and a half to start.

Thinking is on by default; `"chat_template_kwargs": {"enable_thinking": false}` turns it off.

`run.sh` takes its settings from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | (required) | the model GGUF: the I4R128 file from step 3, or an unconverted GGUF (the first file if split) |
| `DRAFT` | (required for `dflash2`) | the drafter GGUF from step 4 |
| `SPEC` | `dflash2` | how tokens are drafted: `dflash2`, `mtp` (with `MTP` set to an MTP draft GGUF) or `off` |
| `MMPROJ` | (auto) | optional vision projector (`mmproj-BF16.gguf`, [details](#optional-images)); auto-loaded if placed next to `MODEL` |
| `PORT` / `BIND` | `8000` / `127.0.0.1` | where the OpenAI-compatible API listens. There is no API key, so only bind to `0.0.0.0` on a trusted network |
| `SESSIONS` | `4` | requests served at once; more wait in a queue |
| `LEN` | `262144` | context for each request; the model's native limit is `1048576` (1M), e.g. `LEN=1048576 SESSIONS=1 ./run.sh` (untested past 200k) |
| `DF_BASE` / `DF_ROW` | `0.95` / `0.50` | how many drafted tokens DFlash2 checks per step, scaled from gufo's own cost model (`1.0` / `1.0`). These values suit the I4R128 model; `0.85` / `0.45` suited a Q4_K_M-based one |
| `GUFO_DIR` | `./gufo` | where `build.sh` put gufo |
| `NAME` | `qwen4-strix-halo` | container name |
| `DETACH` | `0` | `1` runs the container in the background and has Docker restart it |

Any extra arguments are passed to `gufo serve llm`, e.g. `./run.sh --think off`.

## Results

This recipe as `run.sh` starts it, 5 Dec 2026, `balanced` power profile, thinking off, temperature 0.

**Writing, one user** (short prompt, 512 tokens, median of 3)

| Lists | Code | Prose |
|---:|---:|---:|
| 200 | 136 | 84 |

**Writing, several users at once** (total tok/s over all users, 384 tokens each, one run)

| Users at once | Lists | Code | Prose | First token, mean | First token, slowest |
|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 115 | 80 | 0.31 s | 0.31 s |
| 2 | 245 | 153 | 106 | 0.28 s | 0.28 s |
| 3 | 282 | 166 | 122 | 0.38 s | 0.47 s |
| 4 | 298 | 198 | 138 | 0.44 s | 0.74 s |
| 6 | 277 | 177 | 125 | 4.0 s | 11.6 s |
| 8 | 301 | 187 | 132 | 6.2 s | 12.6 s |

Totals are all generated tokens divided by the wall time, so they include the wait for the first token; the first-token
columns show the worst of the three kinds of text. With the default 4 sessions a fifth user waits for a free one: the total
stays where it is at 4 and the wait shows up as a later first token. `SESSIONS=8` would serve 8 at once; that is untested.

**Reading a prompt, one user**

| Prompt length | Tok/s | Wait for the first token |
|---:|---:|---:|
| 1k | 2,330 | 0.46 s |
| 4k | 2,533 | 1.6 s |
| 8k | 2,545 | 3.3 s |
| 16k | 2,606 | 6.4 s |
| 32k | 2,575 | 12.9 s |
| 64k | 2,499 | 26.3 s |
| 96k | 2,456 | 40.2 s |
| 128k | 2,388 | 54.8 s |
| 160k | 2,345 | 70.0 s |
| 200k | 2,241 | 93.4 s |

**Writing after a long prompt** (tok/s, 320 tokens, one run each)

| Context | Lists | Code | Prose |
|---:|---:|---:|---:|
| 1k | 187 | 132 | 78 |
| 4k | 204 | 121 | 77 |
| 16k | 201 | 128 | 79 |
| 32k | 206 | 111 | 80 |
| 64k | 199 | 128 | 78 |
| 96k | 204 | 123 | 85 |
| 128k | 204 | 123 | 84 |
| 160k | 162 | 99 | 80 |
| 200k | 206 | 106 | 77 |

Writing barely slows as the context grows. The spread between rows comes from how many drafted tokens are accepted, which
varies by up to about 15% from one prompt to the next.

**Sending a long prompt again with a different question.** gufo keeps checkpoints of earlier prompts in RAM (by default half
the free RAM, at most 32 GiB) and resumes from the nearest one, then reads the rest:

| Context | First token, new prompt | First token, same files again | Tokens resumed |
|---:|---:|---:|---:|
| 4k | 1.6 s | 0.85 s | 2,048 |
| 8k | 3.3 s | 0.89 s | 6,144 |
| 16k | 6.4 s | 1.8 s | 12,288 |
| 32k | 12.9 s | 0.21 s | 32,768 |
| 64k | 26.3 s | 6.9 s | 49,152 |
| 96k | 40.2 s | 0.28 s | 98,304 |
| 128k | 54.8 s | 0.91 s | 129,024 |
| 160k | 70.0 s | 19.6 s | 122,880 |
| 200k | 93.4 s | 1.27 s | 202,752 |

Each length had two resends; the table shows the faster. On this machine, with about 18 GB of RAM free, the first resend at
160k and at 200k found no checkpoint and read the whole prompt again (70.2 s and 89.7 s). A rerun at 160k with more RAM free
resumed both resends from 122,880 tokens (18.7 s each): while reading a prompt gufo saves checkpoints every 40,960 tokens and
one at the end, and the end one includes the question, so a new question after the same files cannot use it.

A chat that grows turn by turn does use it. On the same 164k-token prompt, sending it again unchanged gave the first token in
0.10 s (the same reply as the first time), and adding the model's answer plus a follow-up question gave it in 0.14 s, with
34 tokens left to read.

**Against gufo without the patches** (gufo 0.40.0 release, the same model file without I4R128, measured earlier the same day
with an older script whose prompts repeat a few sentences, so take it as a rough comparison)

| | gufo 0.40.0 | **This recipe** |
|---|---:|---:|
| One user: lists / code / prose | 53 / 54 / 54 | **200 / 136 / 84** |
| 4 users, code (total) | 114 | **198** |
| Reading about 4k / 16k / 64k tokens | 2,818 / 2,635 / 2,524 | 2,533 / 2,606 / 2,499 |
| Writing after about 64k tokens | 48 | **78-199** |

The unpatched prompts were 3.7k, 15k and 61k tokens long. Reading short prompts is about 10% slower than unpatched gufo, and
level from 16k up.

How it was measured: lists are "count from 1 to 400", code is a thread-safe LRU cache with TTL in Python, prose is an essay on
how hash maps work. Writing speed is the tokens after the first divided by the time from the first to the last, as the client
receives them. Reading speed is prompt tokens divided by gufo's own prefill time; the wait is wall time on the client. Long
prompts are real source files and documentation from a llama.cpp checkout, with a unique tag at the start of each so that no
first request at a length could reuse a cached one. The first question at each length was a new prompt; the other two asked
something else after the same files. In the multi-user test every user's prompt is different and all are sent at the same
instant. Each run started with a throwaway request. `tools/bench_ctx.py` and `tools/bench_conc.py` run these tests;
`results/` holds the raw output.

## Optional: images

gufo's vision encoder is compiled in and untouched by the patches. Download Unsloth's projector (903 MB) into the model folder:

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 85a51187d937d87d799be9a10fa30732ee31432c \
    --include 'mmproj-BF16.gguf' --local-dir ~/models/qwen4
```

gufo loads `mmproj-BF16.gguf` automatically when it sits next to `MODEL`, or pass `MMPROJ=/path/to/mmproj-BF16.gguf ./run.sh`. Pictures go in the usual OpenAI `image_url` format. In a quick check on the patched build with DFlash2, it passed 3 of 3 synthetic tests (OCR, shape/color counting at 640x480 in 0.35 s TTFT, and reading a 1280x720 bar chart in 1.16 s TTFT, decoding at 114-129 tok/s).

## Output quality

Checked with `tools/eval_quality.py` on 5 Dec 2026, thinking off, temperature 0:

- 6 multi-step maths problems: 5 right. The miss is a problem whose wording gives a fractional number of crates.
- 2 Python tasks, run against hidden tests: 2 pass.
- A code hidden in a 4k-token prompt: recalled.
- One prompt sent alone and by 4 users at once: the 4 batched replies are identical to each other and share their first 100
  characters with the single one, then the wording drifts, as it does with any change of kernel batch shape.

DFlash2 only proposes tokens; the model checks each one, so drafting changes the speed and not the reply. In development runs
of this patch set, greedy replies to the code, prose and maths prompts were byte-identical with the drafter on and off. The
I4R128 re-encoding does change the weights. Before converting, `gguf_to_i4r128` re-encodes a random test matrix and checks a
matrix-vector product against the original; it stops below a cosine similarity of 0.994 (it measures 0.9954). These checks do
not compare the 4-bit model with the original Qwen4-35B-A3B.

## What the patches do

`patches/gufo-strix-halo.diff` holds every change against gufo commit `c4724bfc` (69 files). From open gufo pull requests:

- **DFlash2 drafter** (#1660): runs RadixArk's 7-token block drafter against Qwen4, and adds the converter `make_drafter.sh`
  uses.
- **I4R128 experts** (#1608): routed experts stored as 4.125-bit Hadamard-rotated weights, with a fused two-launch MoE and
  matrix-core prompt passes.
- **Smaller ones**: hyper-connection mixers re-encoded as Q8_0 (#1631), BF16 PLE projections through a dense GEMM (#1674,
  merged upstream since), n-gram rows read through the OS page cache (#1671).

Made for this repository:

- **Qwen4 on I4R128**: enables the format for this model, skips unused expert-count copies, and batches up to 32 rows so that
  4 users share one pass over the expert weights.
- **Native Q4_K / Q6_K kernels**: the routed down experts and the dense layers run in their own formats instead of being
  converted to Q8_0, with pipelined decode kernels, a fused gated-dense step and matrix-core (WMMA) prefill.
- **Wave32 Q5_K MoE**: batched expert kernels for several users at once.
- **DFlash2 settings**: `GUFO_DFLASH2_BASE_SCALE` and `GUFO_DFLASH2_ROW_SCALE` (`DF_BASE`, `DF_ROW` in `run.sh`) scale how
  widely each step is verified, because I4R128 makes every extra row cheaper than gufo's cost model assumes.

`tools/gguf_to_i4r128.cpp` is a multi-threaded converter for any Qwen4-35B-A3B GGUF whose experts are Q4_K, Q5_K, Q6_K or
Q8_0. It writes the 120 routed-expert tensors as I4R128, adds the per-layer sign vectors the rotation needs, and copies
everything else unchanged.

## Limits

- One machine, one model file and the `balanced` power profile. Vision (`mmproj-BF16.gguf`) was only smoke-tested (3 images), not benchmarked across resolutions.
- `SPEC=mtp` and `SPEC=off` are passed through to gufo but were not measured here.
- Made against gufo commit `c4724bfc` of 4 Dec 2026. Expect to redo the patch when gufo changes these files.

## Credits

- [gufo](https://github.com/gufo-org/gufo) and its contributors, and the authors of the pull requests above:
  mminggmmingg (#1660, #1631), doctorjei (#1608, #1671) and Chr1s28 (#1674).
- [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the UD-Q4_K_XL GGUF.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the DFlash2 drafter. Its page lists no licence, so it is not
  part of this repository.

## Licence

MIT, see `LICENSE`. `patches/gufo-strix-halo.diff` modifies gufo (MIT, copyright the gufo contributors); `NOTICE` lists what
it contains and whose it is. The model weights are not part of this repository; Qwen4-35B-A3B is released by Qwen under
Apache-2.0.
