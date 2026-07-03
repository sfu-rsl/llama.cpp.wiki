# Loading Qwen3-8B (&& 32B) in an 8 GB Docker Container — They both died.

I'm using this page for both 8B and 32B run as I found both model runs (the failure to anyway) behaved nearly identical.

Using `llama.cpp` to run `qwen3-8B and qwen3-32B` (Q4_K_M, 8.19B params, file size 4.68 GiB / 4.90 BPW, 399 tensors) inside a container capped at **8 GB RAM**. One run has `--no-mmap` forced, the other allows `mmap=true`. Both go through the same two-pass sequence (a `no_alloc=1` fit-check, then the real `no_alloc=0` load), and **both die at the identical instant** — immediately after the KV cache buffer finishes allocating, before compute-buffer reservation ever runs.




---

## Summary of all passes

| Run | Pass | Purpose | `no_alloc` | mmap | n_ctx | KV cache | Weight buffers (actual) | Fit-check: total / free (reported) | How it ended |
|---|---|---|:---:|:---:|---:|---:|---|---|---|
| **no-mmap** | 1 — Fit probe | Budget projection | `1` | `false` | 40960 | 5760 MiB (dummy, 0 committed) | n/a (`no_alloc`, nothing loaded) | 15991 MiB total / 8497 MiB free → **"successfully fit params"** | ✅ Passes — incorrectly |
| **no-mmap** | 2 — Actual load | Real tensor read + repack | `0` | `false` | 40960 | 5760 MiB (real, requested) | CPU: 1589.69 MiB + CPU_REPACK: 3199.50 MiB = **4789.19 MiB** | — | ❌ Dies — log stops mid-KV-cache alloc |
| **mmap** | 1 — Fit probe | Budget projection | `1` | `false`* | 40960 | 5760 MiB (dummy, 0 committed) | n/a (`no_alloc`, nothing loaded) | 15991 MiB total / 8497 MiB free → **"successfully fit params"** | ✅ Passes — incorrectly |
| **mmap** | 2 — Actual load | Real tensor read + repack | `0` | `true` | 40960 | 5760 MiB (real, requested) | CPU_Mapped: 4762.19 MiB + CPU_REPACK: 3199.50 MiB = **7961.69 MiB** (virtual) | — | ❌ Dies — log stops mid-KV-cache alloc, same line as no-mmap |

The fit-check probe (`no_alloc=1`) runs with `mmap=false` in both logs regardless of the final setting — it's a metadata-only sizing pass and doesn't touch the mmap path.

**Both runs die on the exact same log line**, at the exact same point in the sequence:

```
llama_kv_cache:        CPU KV buffer size =  5760.00 MiB
```

No `sched_reserve`, no compute-buffer size, no `common_memory_breakdown_print` table, no further output; in either log. The cutoff is consistent with a kernel OOM kill, not an application-level error.

---

## Pass 1 — Fit-check probe (`no_alloc=1`, both runs identical)

Nothing is loaded — it's a dry-run to size up how much memory llama.cpp expects the model to use.
```
common_memory_breakdown_print: | memory breakdown [MiB] | total  free  self  model  context  compute  unaccounted |
common_memory_breakdown_print: |   - Host               |             7493 =  1589 +   5760 +    144              |
common_memory_breakdown_print: |   - CPU_REPACK         |             3199 =  3199 +      0 +       0              |

common_params_fit_impl: projected to use 7493 MiB of host memory vs. 15991 MiB of total host memory
common_params_fit_impl: will leave 8497 >= 1024 MiB of system memory, no changes needed
common_fit_params: successfully fit params to free device memory
```

Two problems here, both of which mean this "pass" is unreliable:

1. **CPU_REPACK is left out of the comparison**, the check compares `7493` (Host bucket only) against `15991` (total), never adding the `3199` MiB CPU_REPACK bucket. Real projected total is `7493 + 3199 = 10692 MiB`.
2. **`15991 MiB` is not the container's memory budget.** The container is capped at 8 GB (8192 MiB) per Docker limits, but the fit-checker is reporting ~15.6 GiB of "total host memory" — this looks like it's reading the *host machine's* physical RAM.

Expectations: It expects to only need 7493 from 15.6GB Memory.
Reality: It needs `10692 MiB` and only has ~8GB available from Docker container memory cap.

---

## Pass 2 — Actual load

### Weight loading — where the two runs actually differ

**no-mmap** (`mmap=false`):
```
load_tensors: loading model tensors, this can take a while... (mmap = false, direct_io = false)
done_getting_tensors: tensor 'token_embd.weight' (q4_K) (and 182 others) cannot be used with
                       preferred buffer type CPU_REPACK, using CPU instead
load_tensors:          CPU model buffer size =  1589.69 MiB
load_tensors:   CPU_REPACK model buffer size =  3199.50 MiB
```

**mmap** (`mmap=true`):
```
load_tensors: loading model tensors, this can take a while... (mmap = true, direct_io = false)
done_getting_tensors: tensor 'token_embd.weight' (q4_K) (and 182 others) cannot be used with
                       preferred buffer type CPU_REPACK, using CPU instead
load_tensors:   CPU_Mapped model buffer size =  4762.19 MiB
load_tensors:   CPU_REPACK model buffer size =  3199.50 MiB
```

**Tensor accounting:** The model has 399 individual weight matrices ("tensors"). llama.cpp has to decide, tensor by tensor, which memory layout each one goes into:

`183 tensors` (token_embd.weight + 182 others — f32 and q6_K types, plus that one embedding) `aren't eligible` for the fast SIMD repack format, so they stay in their normal layout, in a regular buffer.

`216 tensors` (the rest — mostly q4_K) `are eligible`, so llama.cpp reads them and writes a second, reformatted copy into the CPU_REPACK buffer.

**Crash comparison:**
- In **no-mmap**, the 183 non-repacked tensors are malloc'd once (`CPU model buffer = 1589.69 MiB`), and the 216 repacked tensors are read once and written once into `CPU_REPACK` (`3199.50 MiB`). **Total real memory for weights ≈ 4789.19 MiB** — this lines up almost exactly with the file's own size (4.68 GiB ≈ 4790.6 MiB).
- In **mmap**, the *entire file* gets mapped (`CPU_Mapped = 4762.19 MiB`, essentially the whole model), and then the 216 repack-eligible tensors are *also* read out of that map and duplicated into a second, fully physical `CPU_REPACK` buffer (`3199.50 MiB`). For a window during load, roughly two-thirds of the model's bytes effectively exist twice in memory — once passing through the mmap'd/page-cache region, once as the repacked heap copy.

**Why this matters to the crash:** 

In both scenarios, they repack.  But mmap and no-mmap differ how it is handled.

**no-mmap**, reads the file in chunks:
For `non-repacked tensors:` It allocates heap space once (CPU model buffer = 1589.69 MiB) and reads the data directly into it.
     - **Possible explaination for memoery size difference**
     For `repack-eligible tensors:` It reads the original raw bytes from the file into a small temporary buffer, shuffles/repacks them, writes the optimized result directly into the CPU_REPACK buffer (3199.50 MiB), **and immediately discards** the temporary raw bytes.

     Because it discards the original raw bytes sequentially as it goes, the original and the copy never truly coexist at the same time. The total memory footprint remains tightly contained around the actual weight size.
-
**mmap**, maps the entire 4.68 GiB file into the virtual address space all at once (CPU_Mapped = 4762.19 MiB).

The engine leaves the `183 non-repacked tensors` right where they are inside that memory map.


- **Possible explaination for memoery size difference**
For the `216 repack-eligible tensors`, the engine **reads** them out of that mmap region, processes them, **and writes** them into a brand-new, completely separate heap allocation (CPU_REPACK = 3199.50 MiB).

The mmap issue: The operating system does not automatically realize that you are "done" with the raw bytes inside the memory map. Because the whole file is mapped, those original, un-repacked versions of the 216 tensors stay resident in your system's page cache/RAM while the new CPU_REPACK buffer is being filled.

Repacking more than half the model means, a large chunk of the model's bytes effectively exist twice in memory — once in their original form, once in the repacked copy. That's exactly where the 3199.50 MiB CPU_REPACK figure comes from, and it's why total weight memory (4789 MiB no-mmap / up to 7962 MiB mmap) ends up noticeably bigger than the 4.68 GiB file size would suggest at a glance.

### Context creation — KV cache requested, then silence

Both logs proceed identically from here:

```
llama_context: n_ctx         = 40960
llama_context: n_ctx_seq     = 40960
...
llama_kv_cache: layer   0: dev = CPU
...  (36 layers total)
llama_kv_cache:        CPU KV buffer size =  5760.00 MiB
                                                              ← log stops, no further lines
```

```
size = 2 (K + V) × n_layer × n_embd_k_gqa × n_ctx × sizeof(f16)
     = 2 × 36 × 1024 × 40960 × 2 bytes
     = 5760.00 MiB   (K: 2880.00 MiB, V: 2880.00 MiB)
```

`n_ctx = 40960` - the model can consider up to 40,960 tokens (words/word-pieces) of context at once — the model's trained maximum context window, pulled from the GGUF file's metadata (qwen3.context_length = 40960). It is built-in default, not set.

`5760 MiB` - what llama.cpp calculates it needs to actually store the KV cache for all 40,960 possible token positions, across all 36 layers, up front.

---

## Was this crash KV cache buildup, or the weights?

In Pass 1 (no_alloc=1, the dummy probe), here's what prints around the KV cache, in order:

```
624: I llama_kv_cache:        CPU KV buffer size =     0.00 MiB
625: I llama_kv_cache: size = 5760.00 MiB ( 40960 cells,  36 layers,  1/1 seqs), K (f16): 2880.00 MiB, V (f16): 2880.00 MiB
626: I llama_kv_cache: attn_rot_k = 0, n_embd_head_k_all = 128
...
630: I sched_reserve: reserving ...
...
644: I sched_reserve:        CPU compute buffer size =   144.01 MiB
648: I common_memory_breakdown_print: | memory breakdown [MiB] | ...
```

In Pass 2 final line logs: 

```
1494/1496: I llama_kv_cache:        CPU KV buffer size =  5760.00 MiB
[nothing else — file ends]
```

That first line only gets printed after the actual buffer has been allocated — llama.cpp has to already know the real byte count before it can print 5760.00 MiB. So the malloc/allocation call for the KV cache did complete, or at least completed enough to report its own size. But the very next line of code — which in a successful run fires essentially immediately after — never ran.

That gives a very narrow window for where the process died: at or immediately after the KV cache allocation completes, but before the next line of logging code executes.

---

## Key numbers side by side

| | no-mmap | mmap |
|---|---|---|
| File size | 4.68 GiB (4.90 BPW) | 4.68 GiB (4.90 BPW) |
| Tensors repacked | 216 of 399 | 216 of 399 |
| Non-repacked buffer | CPU: 1589.69 MiB | CPU_Mapped: 4762.19 MiB |
| CPU_REPACK buffer | 3199.50 MiB (real, malloc'd) | 3199.50 MiB (real, malloc'd) |
| Total weight footprint | 4789.19 MiB | 7961.69 MiB (virtual; real RSS likely lower) |
| Fit-check verdict | "successfully fit params" (incorrect) | "successfully fit params" (incorrect) |
| Reported total / free | 15991 MiB / 8497 MiB (both figures wrong for this container) | 15991 MiB / 8497 MiB (both figures wrong for this container) |
| n_ctx | 40960 (model default, unmodified) | 40960 (model default, unmodified) |
| KV cache requested | 5760.00 MiB | 5760.00 MiB |
| Combined demand at death | ~10,549 MiB | ~10,549–13,721 MiB |
| Container cap | 8192 MiB | 8192 MiB |
| Outcome | Dies immediately after KV buffer print — no further log lines | Dies on the identical line — no further log lines |

---

## This Weeks's Build Commands 
❌ ❌
**No mmap**

```
./build/bin/llama-cli --model models/qwen3-32B --prompt "Hello" --n-predict 1 --no-mmap   -ngl 0   -v   2>&1 | tee /experiment/llama.cpp/run_nommap.log
```

**With mmap**

```
./build/bin/llama-cli --model models/qwen3-32B --prompt "Hello" --n-predict 1 --mmap   -ngl 0   -v   2>&1 | tee /experiment/llama.cpp/run_mmap.log
```

## Update
In previous meetings, I added code directly into the source code for KV cache to use mmap as llama.cpp does for loading weights and that successfully ran qwen3 at 32B model.  It remains a mystery to me why even with the explicit mmap kv-cache patch added to the source code, llama.cpp still tries to get 5760 MiB at once. 

I wonder if the patch is active???

## New Build Commands 
✅ ✅

**With mmap**

```
./build/bin/llama-cli --model models/qwen3-32B --prompt "Why is water clear but the sea black?" --n-predict 4096 --mmap --no-repack -ctk q8_0 -ctv q8_0 -ngl 0 -c 512 -v 2>&1 | tee /experiment/llama.cpp/run_mmap.log
```

**Flags Added**

```
--no-repack 
-ctk q8_0 
-ctv q8_0 -ngl 0 
-c 512 
```

`--no-repack (or -nr):` Modern versions of llama.cpp automatically try to duplicate and restructure the model's math matrices into a SIMD-optimized format inside a CPU_REPACK buffer. When combined with --mmap, this effectively forces two-thirds of the model to exist twice in memory simultaneously, skyrocketing your memory usage and instantly triggering an OOM. Disabling it stops the allocation of that heavy ~3.2 GB CPU_REPACK buffer.  

I have not tried running the model without this flag.  

`-ctk q8_0 and -ctv q8_0:` This quantizes the Key and Value layers of your KV cache down to 8-bit precision instead of the default -> reduce memory footprint.

`-c 512:` This number is the highest I can go without OOMing, you can reduce this number.


