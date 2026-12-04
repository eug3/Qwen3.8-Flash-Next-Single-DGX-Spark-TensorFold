<h1 align="center">Qwen3.8 Flash Next on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>upstream recipe by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a> · this fork serves two Sparks on an internal network</sub>
</p>

> **Language:** the Chinese version is the default — [`README.md`](README.md). This file is the English one.
> **What this fork changes:** the engine is TensorFold **v1.3.8** (`fb00ac31`) with patches `0002`–`0017`, served on two Sparks
> (138, 139) at `PARALLEL=4`. Three patches are ours: `0016` (keepalives while a reply is held back), `0017` (a configurable
> grammar compile limit, with `libtfgrammar` built from source); the rest of the v1.3.8 port and the Spark stack (`0014`/`0015`)
> come from upstream PR #94. Details live in [`CHANGELOG.md`](CHANGELOG.md).

Serves **[`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)** (NVFP4 routed
experts, MXFP8 attention and shared expert — NVIDIA's quantization-aware-distilled export, close to bf16 per its model card) at
revision `b9ce18a6`, ~96 GiB on disk and ~81 GiB of memory to load with vision on. One GPU, a native **262,144-token** window
(this engine has no YaRN), `PARALLEL` requests at once, through an OpenAI-compatible API.

## Quick start

```bash
git clone https://github.com/eug3/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
./start.sh          # first run builds the image and downloads the checkpoint; later starts just load
```

```bash
curl -s http://<spark-ip>:8888/v1/models
curl -s http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 1000 }'
```

Any OpenAI client works (`base_url=http://<spark-ip>:8888/v1`, model `Qwen3.8-Flash-Next`). The model thinks before it answers, so
give replies enough `max_tokens`; `"draft": false` serves one token at a time as a reference. Also: `./start.sh restart`,
`./stop.sh`, `docker logs -f qwen38-flash-next-tf`, `curl http://<spark-ip>:8888/health`.

## Performance

`tools/bench_streams.py` (greedy, `--streams 1,2,4 --sizes 5000,12000,40000 --reps 3`), same Spark and day, `PARALLEL=4`, fp8 KV:

| | v1.2.7 + its 13 patches | **v1.3.8 + `0002`–`0017`** | Change |
| --- | ---: | ---: | ---: |
| Prefill 4.0k / 9.5k / 31.5k tokens (tok/s) | 2,434 / 2,483 / 2,431 | **2,621 / 2,795 / 2,837** | **+8% / +13% / +17%** |
| First token at 31.5k tokens | 12.94 s | **11.08 s** | -1.9 s |
| Decode prose, 1 / 2 / 4 streams (total tok/s) | 61.1 / 116.0 / 202.3 | 61.2 / 119.1 / 214.2 | +0% / +3% / +6% |
| Decode code, 1 / 2 / 4 streams (total tok/s) | 53.4 / 99.4 / 177.8 | 52.6 / 101.2 / 185.0 | -2% / +2% / +4% |

The second Spark: prose 59.3 / 215.0 and code 50.3 / 185.6 tok/s at 1 / 4 streams, prefill 2,589 / 2,881 tok/s.

**Sampled, thinking, grammar-masked traffic** (the GSDJ Sense shape: sampling on, thinking high, a forced named tool call with a
JSON schema, `parallel_tool_calls: false`), both Sparks probed at the same time: aggregate **63.6 / 101.8 / 129.9 / 152.9 tok/s**
at 1 / 2 / 3 / 4 streams against 70.9 / 106.7 / 133.4 / 155.6 on v1.2.7, and completion tokens over the whole request's wall time
33.5 / 26.9 / 23.4 / 20.3 against 35.6 / 27.9 / 23.1 / 20.2 — **level**.

> **Measuring rule:** take a sampled reply's rate over the whole request's wall time. A call the one-call policy holds back leaves a
> silent tail at the end of the stream, so a rate divided by the last data event inflates the older build. An early reading here
> that called this build 3 to 8 times slower mixed Magpie logs from different times and used that divisor; it does not reproduce.

Upstream's own run of v1.3.8 with `0002` to `0015` at `PARALLEL=5`: prose 62.2 / 172.5 / 253.9 and code 53.4 / 148.1 / 224.8 tok/s
at 1 / 3 / 5 streams, prefill 2,750 / 2,906 / 2,699 tok/s at 4k / 31k / 126k. The v1.1.4 build's sparkDash tables moved to
[`docs/performance-baseline.md`](docs/performance-baseline.md); they are **not comparable** with the `bench_streams.py` figures
above (shorter prompts, and its code rows leave thinking on).

## Checks

v1.3.8 with `0002`–`0017`, passing on both Sparks: `tools/exact.py` (538 drafts accepted, every reply equal to the `"draft": false`
one), `exact.py --pad 3000` (555 drafts), `tools/toolcheck.py` 3/3, `tools/visioncheck.py`, `tools/prompt_reuse.py 30000`
(31,557 tokens cold in 12.2 s, follow-ups 99.3%), `tools/context_boundary.py --context 262144` (16 checks), a 200k `needle.py`
(83.5 s, found), the boot window self-check (1,176/1,176), and a load of 73 s / 70 s.

Version by version:

| Build | Patches | What the comparison said |
| --- | --- | --- |
| **v1.3.8** | `0002`–`0017` | against v1.2.7: prefill +8/+13/+17%, first token -1.9 s, decode +0 to +6%, sampled grammar traffic level |
| v1.3.8 (PR #94) | `0002`–`0015` | at `PARALLEL=5`: prose 253.9 / code 224.8 tok/s at 5 streams, prefill 2,699 tok/s at 126k |
| v1.3.6 | `0002`–`0005` | against v1.3.5: decode within 0.5%, prefill 0 to 0.9% faster |
| v1.3.5 | `0002`–`0005` | against v1.3.4: decode within 0.5%; `WINDOW_CHECK` makes a lone stream repeating text ~25% faster |
| v1.3.4 | `0002`–`0005` | against v1.3.2: both within 0.5%; `GATHER_EARLY` +4.7% sampled at 5 streams |
| v1.3.2 | `0001`–`0005` | against v1.3.0: decode within 0.5%, the fused read-out +4% prefill |
| v1.2.7 | `0001`–`0004` | against v1.1.4: decode +1/+17/+37%, prefill -9/-16/-15% |

Every figure has its raw record in [`CHANGELOG.md`](CHANGELOG.md).

## Requirements

- A DGX Spark (or another 128 GB GB10) with nothing else large on the GPU: a start needs about **107 GiB** of `MemAvailable`
  (loading takes ~81 GiB).
- Docker with the NVIDIA container runtime, your user in the `docker` group.
- About **160 GB** free disk (96 GiB checkpoint plus the image); keep 100 GB free.
- Optional: the `hf` CLI and a Hugging Face token (`ABLIT=1` needs one, its overlay is gated).

## Configuration

Every setting is in [`scripts/config.sh`](scripts/config.sh); override from the environment or a `.env` next to `start.sh`
(the environment wins).

| Variable | Default | Meaning |
| --- | --- | --- |
| `PARALLEL` | `5` | requests decoded together; one that would not fit is refused. **This fork serves 4** |
| `CONTEXT` | `262144` | prompt + reply window; 262,144 is the maximum (this engine has no YaRN extension) |
| `KV_DTYPE` | `fp8` | lossy (~98.8% top-1 agreement with bf16, about 1.8x the pool); `bf16` is exact |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | kept free when the pool is sized; a Spark below it is refused |
| `DRAFTS` / `TEMPERATURE` / `TOP_P` / `TOP_K` | `1` / `1.0` / `0.95` / `20` | MTP drafts and the default sampling; a request's own values win |
| `THINKING` / `MAX_TOKENS` | `1` / `32768` | think first; the reply budget when a request sets none |
| `VISION` / `VISION_URLS` | `1` / `0` | images; `VISION_URLS=1` also fetches public `https://` URLs |
| `PDF` | `0` | `1` accepts PDF document parts (engine PDFium, 32 MiB / 16 pages, needs `VISION=1`) |
| `VIDEO` | `0` | `1` accepts `video_url` parts (see below) |
| `TENSORFOLD_MAX_IMAGES` / `TENSORFOLD_IMAGE_TOKENS` | `50` / `16384` | image groups a request may carry and the rows they share (4,096 at most an image) |
| `TENSORFOLD_GRAMMAR_COMPILE_MS` | `30000` | **patch `0017`**: the longest a request waits for its JSON schema's grammar. TensorFold's own limit is a fixed 2000 ms; a schema with wide enums takes 2 to 5 s on a busy Spark, past which the request is a 400 |
| `TF_FLASHNEXT_CHUNK` / `_CHUNK_SOLO` | `3072` / `4096` | prompt rows a pass (beside a decoding stream / solo) |
| `TF_FLASHNEXT_PROMPT_MX128` | `640` | MXFP8 prompt projections at or above this width take patch `0004`'s tile; `0` keeps the exact kernels |
| `TF_FLASHNEXT_CONFIDENCE` / `_DRAFTS` | `-0.4` / `6` | the draft chain's stop rule and per-round cap (drafts only, never a reply) |
| `TF_FLASHNEXT_ATTN_LANES` / `_FUSED_SPLIT` / `_PDL` / `_READOUT_FUSED` / `_GATHER_EARLY` / `_WINDOW_CHECK` / `_PROMPT_EXPERT_FAST` / `_PREFILL_MTP_LEAN` | `1` | the upstream and `0014`–`0015` accelerators, bit-identical or prompt-only; set `0` to A/B them |
| `TF_FLASHNEXT_PROMPT_FP4_TC` / `_QSA_TC` / `_GDN_WY` / `_MOE_B16` | `0` | experimental switches that change the numbers, off by default |
| `CHECKPOINT` / `MODEL_REVISION` | `nvfp4` / `b9ce18a6…` | `int4` is not supported on this branch; `MODEL_ID` names another directory of the same format |
| `ABLIT` | `0` | `1` serves the checkpoint with drowzeys's house-qsa abliteration overlay (gated, needs `HF_TOKEN`) |

## Images and video

Images go as OpenAI content parts (JPEG / PNG / WebP; up to 50 an request, 10 MB each, 64 MB in all; all images share 16,384 rows,
4,096 at most an image, 256 with `"detail": "low"`). The engine decodes them itself (libjpeg-turbo, libwebp) and runs the 27-layer,
0.84 GiB tower on the GPU.

**Video is opt-in: `VIDEO=1 ./start.sh restart`** (needs `VISION=1`). The engine samples at 2 frames a second and gives the tower two
frames a group; decoding runs through `libtfvideo.so` (TensorFold's `tf_video.c` over a static FFmpeg 9.0.2 with only the codecs and
demuxers it needs), kept in `/opt/tensorfold/libexec/tfvideo` — off every path the server probes, so with the default `VIDEO=0` a
`video_url` part is refused and nothing links FFmpeg; `VIDEO=1` puts that directory on the loader's path and passes
`--vision-video-tokens`. Up to 4 clips a request, 256 frames a clip, sharing the 50-group / 16,384-row budget with images (about 50
seconds of footage at the defaults). The patch is chai-md's PR #90 (`patches/0005`).

> **Not measured on a Spark yet:** the video patch compiles (`zig build check-native-cuda-host`) and `zig build video` makes the
> library, but no live video request has been served here, and `tools/visioncheck.py` covers images only.

## What `start.sh` and `scripts/prepare.sh` do

`start.sh` runs five steps: `prepare.sh` when the image or checkpoint is not current, the argument/port/memory checks (a typo
leaves a running server alone), the launch, a load watch that stops below 9 GiB of `MemAvailable`, then the smoke test and the LIVE
line. `FOREGROUND=1` stays attached, `DRY_RUN=1` only prints the command, and extra arguments go to `tensorfold-native serve`
(`./start.sh restart --context 131072`).

`prepare.sh` builds `tensorfold-qwen38:v1.3.8-fb00ac3`: TensorFold v1.3.8 with every `patches/*.patch`, Zig 0.17.0, the
libjpeg-turbo and libwebp decoders, FFmpeg 9.0.2 with `libtfvideo.so`, `libpdfium.so`, on `nvcr.io/nvidia/pytorch:26.07-py3`, with
`fatbins native video grammar`. `libtfgrammar.so` is built in the image from TensorFold's shim over the xgrammar release it pins
(v0.2.8), so `patches/` reach the shim — patch `0017` depends on it. Then it downloads and verifies the checkpoint
(`qwen4_exp` ModelOpt NVFP4, 21 shards).

`scripts/harden.sh` (opt-in) cuts the NGC parts this recipe never runs into a layer of its own and tags
`tensorfold-qwen38:<tag>-hardened-<hash>`, leaving `$IMAGE` alone; serve it with `IMAGE=<that tag> ./start.sh restart`. Two knobs,
both off: `APT_UPGRADE=1` and `PIP_UPGRADE="urllib3==2.8.0 pillow==13.0.0"`. **No scanner is called and no CVE count is promised**;
what it promises is a gate (`--help` still runs, the decoders are where the engine looks, the download path's Python and `hf` CLI
are still there), and it removes the tag if the gate fails. Expectation: **the image does not get smaller** — the purged files stay
in the base's layers as whiteouts.

## KV and memory

One token's cache: bf16 30,784 bytes (7.52 GiB for a full window), fp8 17,888 (4.37 GiB). The default checkpoint leaves a pool of
about **27 to 29 GiB** (roughly 1.4 to 1.6 million fp8 tokens) — `MemAvailable` after loading, minus a 9 GiB reserve, minus 2 GiB for
the vision path when `VISION=1`. Every stream gets a full window at start (4.78 GiB each) and a `PARALLEL` that does not fit is
refused; the rest is prompt cache (about 3.4 to 5.1 GiB, a cap rather than a reservation). **262,144 is this build's maximum**: the
Flash Next CUDA engine has no YaRN, and `start.sh` stops any larger setting. Exhausting unified memory freezes the machine, so keep
9 GiB free under load.

## Thinking and sampling

- The model thinks first. `chat_template_kwargs.enable_thinking=false` turns that off; `reasoning_effort` takes `low`, `medium` or
  `xhigh`. Reasoning comes back in `reasoning_content`, the answer in `content`.
- A reply that spends its whole `max_tokens` thinking returns empty `content`: `thinking_budget` (a request field, or
  `--thinking-budget N` as a server default) closes the think block after that many tokens.
- Without a `seed`, a sampled request draws a fresh one; send `seed` or start with `--prompt-seed` for reproducible replies.
- A nonzero `presence_penalty` or `frequency_penalty` is refused with HTTP 400 (since v1.2.7); steer repetition with `top_p`,
  `top_k`, `min_p`, `temperature`.
- A control token (`<|endoftext|>`, `<|im_end|>`) written while thinking ends the turn right there with empty `content`; a client
  can treat that as a failed turn and retry with thinking off.
- **`tool_choice: "required"`, a named function and structured output** are enforced by `libtfgrammar.so`;
  `TENSORFOLD_GRAMMAR_COMPILE_MS` (30 s here) sets how long a schema may take to compile. With thinking off, the grammar forces a
  call from the first token and the function is picked from that start, which can be less relevant than `auto` with many tools.

## API notes

- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` (Anthropic), `/v1/models`, `/tokenize`,
  `/detokenize`, `/health`, and Prometheus `/metrics`.
- HTTP 400: `logprobs` / `top_logprobs`, `n` other than 1, a nonzero presence/frequency penalty, and a request past the window.
- When the KV pool is full a request is refused, not queued: admission reserves prompt plus `max_tokens` and frees kept states
  first. A request whose prompt plus `max_tokens` equals `--context` is admitted (`tools/context_boundary.py` covers it).
- **Streaming keepalive:** patch `0016` sends `--sse-keepalive` (15 s) whenever nothing has reached the client for the period, a held
  call included. **A proxy that parses SSE and writes its own frames drops comment lines**, so LiteLLM in front of this server still
  sends its own client nothing while such a call is held; the heartbeat has to be added on the proxy side too.

## What the patches are

`patches/*.patch` are this recipe's changes to TensorFold v1.3.8 (`fb00ac31`), applied in order with `git apply`:

| Patch | What it does |
| --- | --- |
| `0002` | image budget 16,384 tokens (the quantized vision tower loads itself since upstream v1.3.3) |
| `0003` | fp8 KV for Flash Next: five full windows fit where bf16 fits three, with an fp8 attention reader and the MTP head's cache policy |
| `0004` | MXFP8 prompt projections on a 128 x 128 tile (block scales folded into the weights), prefill +7-9%; `PROMPT_MX128=0` turns it off |
| `0005` | video parts on the CUDA engine (the sampler and patchifier are upstream's; decoding needs `VIDEO=1`) |
| `0006` | prompt passes mix the hyper-connection up-projection in its epilogue and write the shared expert's down straight to its slot (same bits) |
| `0007` | the verify pass's `lm_head` in two exact stages (same bits, composed with upstream's batched `drawsMany`) |
| `0008` | opt-in W4A4: prompt routed MoE `gate_up` on FP4 mma (changes the numbers, off by default) |
| `0009` | prompt attention stages raw fp8 KV codes and widens in registers, about 25% faster attention (same bits) |
| `0010` | opt-in: QSA indexer scores on bf16 tensor cores (about 3x, changes the top-512 near-ties) |
| `0011` | opt-in: the DeltaNet recurrence chunkwise in the WY form (not bit-exact, off by default) |
| `0012` | the next prompt chunk's n-gram file hints run on a helper thread, saving a 120-160 ms host gap (same bits) |
| `0013` | opt-in: MoE slots in bf16, halving the bytes the down kernels write and the write-back reads (changes the numbers) |
| `0014` | strided MXFP8 prompt tiles and grouped `qmmf` decode launches for the shared expert's gate+up |
| `0015` | BF16 scale-folded NVFP4 prompt expert K32 tiles, Blackwell PDL, strict environment registration |
| **`0016`** | **the SSE keepalive counts from the stream's last real write and is asked every loop pass, so a held tool call is no longer silent; replies unchanged** |
| **`0017`** | **`TENSORFOLD_GRAMMAR_COMPILE_MS`, a configurable grammar compile limit (30 s here), with `libtfgrammar` built from source in the image** |

TensorFold has carried most of the v1.1.4 series since v1.2.7 itself (`SAMPLED_HEADS`, `KEEP_LATE`, `SHARED_SIDE`, `GDN_LANES`,
`CONFIDENCE`, and the rest, set in `config.sh`); `TF_FLASHNEXT_SHARED_DRAFTS` was retired upstream by v1.3.7's `#5265`, which made
that stop rule the default. Attribution is in [`CREDITS.md`](CREDITS.md), and every release's changes and measurements in
[`CHANGELOG.md`](CHANGELOG.md).

## Checks

| Script | What it does |
| --- | --- |
| `tools/exact.py` | greedy replies: drafted, `"draft": false` and concurrent must match (`--pad 3000` for long prompts) |
| `tools/toolcheck.py` | a tool call whose array argument comes back as a JSON array |
| `tools/needle.py` | a passphrase in a ~200,000-token prompt |
| `tools/prompt_reuse.py` | a resumed prompt matches a fresh one |
| `tools/bench_streams.py` / `bench.py` | decode at 1 to 5 streams, prefill 4k to 128k |
| `tools/context_boundary.py` | a prompt plus reply that fills the window succeeds; one token over is refused |
| `tools/visioncheck.py` | image input (a red circle and a blue square) |
| `tools/test_*.py` | offline tests (README claims, harden recipe, INT4 refusal, PDF and video input) |

## Repository layout

```
start.sh / stop.sh   set up and start / stop
scripts/             prepare.sh, config.sh, harden.sh, publish-image.sh, ablit_view.py
patches/             this recipe's changes to TensorFold v1.3.8 (0002-0017)
tools/               checks
docs/                extra documents, including the performance baseline
README.md            the default document, in Chinese · README.en.md this file
CREDITS.md / CHANGELOG.md / NOTICE
```

## License and credits

MIT (see [`LICENSE`](LICENSE)). The model weights follow the checkpoint's own license (the default NVIDIA FP4 export under the
NVIDIA Open Model Agreement, its base model under the Qwen Community License 1.0). The image is a redistributed NVIDIA PyTorch
container, and NVIDIA's software in it is under NVIDIA's agreements.

Engine: [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and the TensorFold contributors. `patches/0002`-`0013` are
MiaAI-Lab's, `0014`-`0015` come from upstream PR #94, `0016`/`0017` and this fork's deployment changes are
[eug3](https://github.com/eug3)'s, and `0005` is chai-md's. Model by the Qwen team, default checkpoint NVIDIA's FP4 QAD export,
grammar runtime xgrammar. The full list is in [`CREDITS.md`](CREDITS.md).

## Rollback

Both Sparks keep the v1.2.7 image `tensorfold-qwen38:v1.2.7-93a2e93`:

```bash
git checkout 4238157 && ./start.sh     # back to v1.2.7 in about 60 s
```