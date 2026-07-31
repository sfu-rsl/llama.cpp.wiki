# Qwen3-Next-80B-A3B-Instruct — Repack vs No-Repack — They Both Passed

Companion piece to the 8B/32B report. Same `llama.cpp` two-pass sequence (a `no_alloc=1` fit-check, then the real `no_alloc=0` load), but two things are different this time, and both matter:

1. **The environment isn't the 8 GB Docker container.** I ran it directly on my local machine of 16GB RAM limit && 256GB storage capacity.
2. **The model isn't a dense transformer and uses Q2 NOT Q4 quantization.** `Qwen3-Next-80B-A3B-Instruct` It's utilizing MoE (512 experts, 10 active).  When processing the tokens, only a small subset of experts are selected.  Previously, the 8B and 32B models used are dense models NOT instruct.

The variable under test this time is **`--no-repack` vs default (repack-on)**, both with `mmap = true`. Neither run crashes. Both complete the run and produced an answer - albeit very slowly.

---

## Summary of all passes

| Run | Pass | Purpose | `no_alloc` | mmap | n_ctx | KV cache (12 attn layers) | RS buffer (36 recurrent layers) | Weight buffers (actual) | Fit-check: total / free (reported) | How it ended |
|---|---|---|:---:|:---:|---:|---:|---:|---|---|---|
| **no-repack** | 1 — Fit probe | Budget projection | `1` | `false`* | 512 | 0 MiB (dummy) | n/a (`no_alloc`, nothing loaded) | n/a | 1536 MiB total / 1527 MiB free (MTL0 device) → **"successfully fit params"** | ✅ Passes |
| **no-repack** | 2 — Actual load | Real tensor read, no repack | `0` | `true` | 512 | 6.38 MiB (real, q8_0) | 75.38 MiB (real) | CPU: 0.00 MiB + CPU_Mapped: **27814.08 MiB** = **27814.08 MiB** | — | ✅ Completes — full generation, stops at `n_ctx` |
| **repack** | 1 — Fit probe | Budget projection | `1` | `false`* | 512 | 0 MiB (dummy) | n/a (`no_alloc`, nothing loaded) | n/a (dummy CPU_REPACK bucket = 60 MiB) | 1536 MiB total / 1527 MiB free (MTL0 device) → **"successfully fit params"** | ✅ Passes |
| **repack** | 2 — Actual load | Real tensor read + partial repack | `0` | `true` | 512 | 6.38 MiB (real, q8_0) | 75.38 MiB (real) | CPU_Mapped: 27814.08 MiB + CPU_REPACK: **60.75 MiB** = **27874.83 MiB** | — | ✅ Completes — full generation, stops at `n_ctx` |

The fit-check probe (`no_alloc=1`) runs with `mmap=false` in both logs regardless of the final setting, same as the 8B/32B case — it's a metadata-only sizing pass.

**Neither run dies.** Both reach `stopped due to running out of context capacity` at `n_tokens = 511/512` as defined by a flag used to limit ctx in my build command and return a complete answer.

---

## Pass 1 — Fit-check probe (`no_alloc=1`)

**no-repack:**
```
sched_reserve:       MTL0 compute buffer size =   274.00 MiB
common_memory_breakdown_print: |   - MTL0 (Intel(R) Iris(TM) Plus Graphics 655) |  1536 = 1527 + (  274 =  0 +  0 +  274) +  -265 |
common_memory_breakdown_print: |   - Host                                       |         28017 = 27814 +  81 +  121              |

common_params_fit_impl: projected to use 274 MiB of device memory vs. 1527 MiB of free device memory
common_params_fit_impl: will leave 1253 >= 1024 MiB of free device memory, no changes needed
common_fit_params: successfully fit params to free device memory
```

```
common_memory_breakdown_print: |   - MTL0 (Intel(R) Iris(TM) Plus Graphics 655) |  1536 = 1527 + (  274 =  0 +  0 +  274) +  -265 |
common_memory_breakdown_print: |   - Host                                       |         27957 = 27753 +  81 +  121              |
common_memory_breakdown_print: |   - CPU_REPACK                                 |            60 =    60 +   0 +    0              |

common_params_fit_impl: projected to use 274 MiB of device memory vs. 1527 MiB of free device memory
common_params_fit_impl: will leave 1253 >= 1024 MiB of free device memory, no changes needed
common_fit_params: successfully fit params to free device memory
```


---

## Pass 2 — Actual load

### Architecture aside: The KV cache is tiny

Qwen3-Next-80B-A3B is not a plain transformer. Of the 48 layers:
- **12 layers** (index 3, 7, 11, 15, … 47 — every 4th layer) are full-attention layers with a conventional KV cache.
- **36 layers** are "Gated Delta Net" linear-attention layers that carry a small fixed-size recurrent state instead of a cache that grows with `n_ctx`.

```
llama_kv_cache: size =    6.38 MiB (   512 cells,  12 layers,  1/1 seqs), K (q8_0): 3.19 MiB, V (q8_0): 3.19 MiB
llama_memory_recurrent: size =   75.38 MiB (  1 cells, 48 layers, 1 seqs 0 rs_seq), R (f32): 3.38 MiB, S (f32): 72.00 MiB
```

Most layers don't even keep a ctx. Of the 48 layers, only 12 read the whole running ctx every time. The other 36 keeps a small fixed-size "summary card" that gets updated as they go, instead of a notebook that keeps growing. That summary-card approach costs 75.38 MB total, and — this is the key part — it stays that size no matter how long the conversation gets.

### Weight loading — where the two runs actually differ

**no-repack** (`--no-repack`, `mmap = true`):
```
load_tensors: loading model tensors, this can take a while... (mmap = true, direct_io = false)
load_tensors:          CPU model buffer size =     0.00 MiB
load_tensors:   CPU_Mapped model buffer size = 27814.08 MiB
```

**repack** (default, `mmap = true`):
```
load_tensors: loading model tensors, this can take a while... (mmap = true, direct_io = false)
done_getting_tensors: tensor 'token_embd.weight' (q2_K) (and 734 others) cannot be used with
                       preferred buffer type CPU_REPACK, using CPU instead
load_tensors:   CPU_Mapped model buffer size = 27814.08 MiB
load_tensors:   CPU_REPACK model buffer size =    60.75 MiB
```

**Tensor accounting:** the model has 843 tensors total. `735 are not repack-eligible` and stay in the mmap'd region, exactly as in the no-repack run. Only `108 tensors are eligible`, totaling **60.75 MiB**.

**Why this doesn't repeat the 8B/32B blowup:** in the 8B/32B report, the model was quantized Q4_K, and Q4_K tensors *are* repack-eligible but **only the small non-Q2_K remainder (108 of 843 tensors, 60.75 MiB) is eligible**, so mmap + repack only ever holds a second copy of a sliver of the model instead of two-thirds of it. 

Same mechanism as 8B and 32B models (mmap keeps the original resident while repack writes a fresh heap copy of eligible tensors) — but negligible consequence, because quantization determines how much of the model that mechanism can actually touch.



That's an expected stop (hit the configured `-c 512` window with `--n-predict` still open), not a crash. Three things keep this well clear of the 8B/32B failure mode:
- **Small context.** `-c 512` instead of the model's 262144 default — nowhere near enough for the KV math to matter even before accounting for the hybrid architecture.
- **Hybrid attention.** Only 12 of 48 layers scale with `n_ctx`, and those are KV-quantized to q8_0.
- **A generous host.** The fit-check budgets only against the ~1.5 GiB Metal device (`-ngl 0`), and the ~27.9 GiB of actual weight/KV/RS memory lands on a host with ~28 GiB free — tight, but not the 8 GB hard cap from the earlier report.

---
## Key numbers side by side

| | no-repack | repack |
|---|---|---|
| File size | 27.16 GiB (2.93 BPW, Q2_K – Medium) | 27.16 GiB (2.93 BPW, Q2_K – Medium) |
| Total tensors | 843 | 843 |
| Tensors repacked | 0 (path skipped) | 108 of 843 (735 excluded — all Q2_K) |
| CPU_Mapped buffer | 27814.08 MiB | 27814.08 MiB |
| CPU_REPACK buffer | — | 60.75 MiB |
| Total weight footprint | 27814.08 MiB | 27874.83 MiB (+60.75 MiB / +0.2%) |
| KV cache (12 attn layers, q8_0) | 6.38 MiB | 6.38 MiB |
| RS buffer (36 recurrent layers) | 75.38 MiB | 75.38 MiB |
| Compute buffers (MTL0 + CPU) | 274.00 + 60.96 MiB | 274.00 + 60.96 MiB |
| Combined actual footprint | ≈ 28230.80 MiB (~27.57 GiB) | ≈ 28291.55 MiB (~27.63 GiB) |
| Fit-check verdict | "successfully fit params" (274 MiB vs 1527 MiB device-free) | "successfully fit params" (274 MiB vs 1527 MiB device-free) |
| Graph splits (bs=512 / bs=1) | 879 / 25 | 856 / 25 |
| Prompt eval | 9847.97 ms / 17 tok — 1.73 tok/s | 13603.72 ms / 17 tok — 1.25 tok/s |
| Generation (eval) | 127261.79 ms / 495 tok — 3.89 tok/s | 119833.07 ms / 495 tok — 4.13 tok/s |
| Total time | 137109.76 ms / 512 tok | 133436.79 ms / 512 tok |
| Outcome | ✅ Completes, full response returned | ✅ Completes, full response returned |

The memory story is a near-wash (+60.75 MiB for repack, +0.2%). The speed story mildly favors repack on generation throughput (4.13 vs 3.89 tok/s) at the cost of slower prompt eval (1.25 vs 1.73 tok/s) — small enough on a single 512-token run to be within normal run-to-run noise rather than a conclusion either way.

---

## Build commands used

**No repack**
```
./build/bin/llama-cli --model models/qwen3-80B --prompt "Why is water clear but the sea black?" --n-predict 4096 --mmap --no-repack -ctk q8_0 -ctv q8_0 -ngl 0 -c 512 -v 2>&1 | tee run80Bnorepack_mmap.log
```

**Repack (default)**
```
./build/bin/llama-cli --model models/qwen3-80B --prompt "Why is water clear but the sea black?" --n-predict 4096 --mmap --repack -ctk q8_0 -ctv q8_0 -ngl 0 -c 512 -v 2>&1 | tee run80Brepack_mmap.log
```

**Final Note:** My local disk does not have to storage capacity to test a Q4 model of the 80B model so its possible that the repack size will be different from the number shown using the Q2 version of 80B model shown in this report.  In the previous report that tested 8B and 32B models, they both used Q4 quantization, not Q2.

