# Performance baseline: the v1.1.4 build's sparkDash tables

This document holds the historical benchmark tables that the README used to carry, so the README stays short. They are the v1.1.4
build's numbers, kept as the record the version-by-version comparisons in the README and `CHANGELOG.md` refer to. sparkDash has
not been re-run on v1.3.8; the current build's numbers are the `bench_streams.py` ones in the README, and the two are not
comparable (see the note under the tables).

> **These tables are the v1.1.4 build's** (TensorFold v1.1.4 with its patches `0001` to `0017`, 2026-10-27), kept as the record the
> version-by-version comparisons below refer to. sparkDash has not been re-run on v1.3.8; the current build's numbers are the
> `bench_streams.py` ones above. The A/B quoted with these tables ran on v1.2.7 with `0001` to `0004`. What has been
> measured is an A/B of the two builds with `tools/bench_streams.py` on the same Spark (2026-11-12, defaults, greedy, 256 tokens, median of 3,
> every stream the same prompt; v1.2.7 here with its default 1,536-row passes):
>
> | | v1.1.4 build | v1.2.7 build | Change |
> | --- | ---: | ---: | ---: |
> | Decode prose, 1 / 3 / 5 streams (total tok/s) | 57.8 / 133.4 / 167.9 | 58.5 / 156.1 / 230.1 | +1% / +17% / +37% |
> | Decode code, 1 / 3 / 5 streams (total tok/s) | 48.2 / 104.0 / 141.3 | 51.9 / 138.8 / 206.8 | +8% / +33% / +46% |
> | TTFT at 5 streams, prose / code (ms) | 440 / 372 | 177 / 173 | -60% / -53% |
> | Prefill 4k / 31k / 126k tokens (tok/s) | 2,329 / 2,566 / 2,397 | 2,108 / 2,166 / 2,047 | -9% / -16% / -15% |
>
> With `TF_FLASHNEXT_CHUNK=3072` (now the recipe's default, as the v1.1.4 build had) v1.2.7 prefilled 2,143 / 2,252 / 2,140 tok/s. With patch `0004`
> (the MXFP8 prompt tile, ported 2026-11-13) it prefills **2,303 / 2,443 / 2,293 tok/s**, 1-5% behind the v1.1.4 build, and a 199,730-token prompt in
> 95.7 s (v1.1.4: 100.7 s). Decode and time to first token are unchanged by `0004` and faster than v1.1.4 at every stream count.
> On v1.3.2 with its fused hyper-connection read-out (`TF_FLASHNEXT_READOUT_FUSED=1`, now the recipe's default) it prefills
> **2,384 / 2,520 / 2,377 tok/s** (2026-11-20), past the v1.1.4 build at 4k and within 2% of it at 31k and 126k, with the same replies.
> v1.3.4 (2026-11-23) prefills the same (2,385 / 2,522 / 2,380 tok/s), and its pooled n-gram gather (`TF_FLASHNEXT_GATHER_EARLY=1`, now the
> recipe's default) makes 5-stream decode on a fresh server 4.7% faster sampled (96.3 to 100.8 tok/s) and 1.3% greedy (111.9 to 113.3).
> v1.3.5 (2026-11-26) prefills the same (2,388 / 2,532 / 2,379 tok/s) and decodes the same, and its boot-checked copy window
> (`TF_FLASHNEXT_WINDOW_CHECK=1`, now the recipe's default) makes one stream repeating a ~1,900-token text 25% faster (314 to 392 tok/s).
> v1.3.6 (2026-11-27) prefills the same (2,386 / 2,532 / 2,385 tok/s), decodes the same and copies the same (393 tok/s), with the same replies.
> v1.3.8 with patches `0002` to `0015` for that run (the recipe now carries `0002` to `0017`) and the current defaults (2026-12-02, `tools/bench_streams.py`, `VISION=1`, `CONTEXT=262144`, `PARALLEL=5`, `fp8` KV) decodes prose **62.2 / 172.5 / 253.9 tok/s** and code **53.4 / 148.1 / 224.8 tok/s** at 1 / 3 / 5 streams, prefills **2,750 / 2,906 / 2,699 tok/s** at 4k / 31k / 126k tokens (peaking at **2,947 tok/s** at 16k), and runs the 199,730-token needle prefill in **81.02 s**.

Numbers for the default checkpoint, **`nvidia/Qwen3.8-Flash-Next-FP4-Local`** (NVIDIA's QAD FP4 export), as `./start.sh` served it: 262,144-token
window, 5 requests at once, fp8 KV, vision on, MTP drafts, TensorFold v1.1.4 with patches `0001` to `0017`. One DGX Spark (GB10), measured with
[sparkDash](https://github.com/MiaAI-Lab/sparkDash)'s Decode and Prefill benchmarks, running on the same Spark as the server (no network between
them). Prose: temperature 0.7, thinking on. Code: temperature 0, thinking off. Aggregate is the sum of the per-request decode speeds; TTFT is the
time to the first token.

How a decode figure is taken (sparkDash's `DecodeBench`): each request streams, and its decode speed is `(completion_tokens - 1) / (time of the last streamed token - time of
the first)`, so TTFT is not in it. The prose prompt asks for a step-by-step explanation of how a hash map works. The code prompts (`DECODE_CODE_TASKS` in sparkDash's
`src/shared/llmPrompts.js`) each name a small Python function or class and end "Output only Python source. No comments, no docstrings, no markdown fences. Then add tests and the helpers this
needs. Keep writing code.", and every concurrent stream gets a different task. MTP drafts pay only when they are accepted, so decode speed depends on the text: a code request that asks for docstrings and
comments, or a different prose prompt, decodes at another speed, and a figure from another harness is comparable only with the same prompts, sampling and thinking setting. `tools/bench_streams.py`
uses its own, shorter prompts and does not turn thinking off for code, so its code rows are not comparable with the table's ([#85](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/85),
[#86](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/86)).

**Decode, prose**

| Concurrent requests | Aggregate | Per request | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 55.6 tok/s | 55.6 tok/s | 136 ms |
| 2 | 95.4 tok/s | 49.4 tok/s | 234 ms |
| 4 | 145.1 tok/s | 38.1 tok/s | 300 ms |
| 5 | 156.1 tok/s | 35.0 tok/s | 370 ms |

**Decode, code**

| Concurrent requests | Aggregate | Per request | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 110.5 tok/s | 110.5 tok/s | 164 ms |
| 2 | 147.2 tok/s | 78.7 tok/s | 212 ms |
| 4 | 192.9 tok/s | 52.7 tok/s | 374 ms |
| 5 | 217.6 tok/s | 48.0 tok/s | 403 ms |

**Prefill** (cold prompts, no prompt-cache hit)

| Prompt tokens | Prefill | TTFT |
| ---: | ---: | ---: |
| 4,134 | 3,050 tok/s | 1.52 s |
| 8,231 | 2,956 tok/s | 2.95 s |
| 16,421 | 2,839 tok/s | 5.95 s |
| 32,807 | 2,735 tok/s | 12.16 s |
| 65,574 | 2,230 tok/s | 29.57 s |
| 131,110 | 2,269 tok/s | 57.94 s |

Three concurrent requests were not part of this run. Against the previous sparkDash run of the db281878 build with patches `0001` to `0015` (same Spark, same
tool; the CHANGELOG has every row): prose aggregate is +10% at one request, +30% at two, +36% at four and +18% at five; code is +63%, +47%, +47% and +45%;
cold prefill is +14.5% at 4k, +14.4% at 8k, +13.5% at 16k, +12.6% at 32k, -4.3% at 64k and +3.3% at 128k. Time to first token under load is higher at four
and five requests (+23% and +39% on prose, +16% and +24% on code) and lower at one (-30% prose, -9% code). The 64k prefill point reads below the 32k and 128k points and
below the 2,331 tok/s of the earlier run; we have not repeated it, so treat it as one noisy reading until we do.

Single-stream prose varied from run to run in the earlier measurements, 46 to 55 tok/s with the same settings (46.2, 46.9, 48.5 and 55.0 tok/s in four runs, about
15%). The one new reading, 55.6 tok/s, is at the top of that range, so the +10% at one request is within the old spread. Run sparkDash on the Spark itself: from
another machine over a slow link it adds the link's round trip to every TTFT (about 1.1 s over a 387 ms Tailscale path in our test) and staggers the requests,
which lowers the multi-stream numbers.

Against our earlier Python-engine build of the same checkpoint (measured the same way on another Spark: prose 54.4, 81.3, 88.5, 101.6 and 123.1 tok/s aggregate
at 1 to 5 requests; code 84.9, 128.3, 142.3, 159.5 and 181.9; prefill 2,315 tok/s at 4k down to 1,889 at 128k), this build is ahead at every point measured:
prose +2% at one request, +17% at two, +43% at four and +27% at five; code +30%, +15%, +21% and +20%; prefill +32% at 4k and +20% at 128k.
The Python numbers come from an earlier run with its own settings, so read these percentages as indicative.
