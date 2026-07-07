# Loading a 12B Q4_0 GGUF without mmap — OOM at the Same Place

A walkthrough of `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` loaded with `mmap=false`. The critical finding: unlike the 70B IQ1_S case — where no-mmap OOM'd during weight loading and mmap rescued it — **both the mmap and no-mmap runs of this model die at the exact same point**: the 4096 MiB non-SWA KV cache allocation. The load strategy is irrelevant here. The failure mode is driven entirely by `n_ctx=262144`.

---

## Summary of the two passes

| Pass | Purpose | `no_alloc` | `mmap` | `n_ctx` | Buffer sizes | How it ended |
|------|---------|:---------:|:------:|--------:|-------------:|--------------|
| **1 — Fit-check probe** | Budget projection | `1` | `false` | 262144 | CPU=0 MiB, CPU_REPACK=0 MiB | ✅ Passes — incorrectly (same bug as mmap run) |
| **2 — Actual load** | Real disk reads + repack | `0` | `false` | 262144 | CPU=542 MiB, CPU_REPACK=6387 MiB | ❌ OOM — log stops at KV cache malloc |

One fewer pass than the 70B doc: because the fit-checker incorrectly predicts success on the first probe, there is no context-reduction attempt and no second probe. The run goes straight from the fit-check pass to the real load.

---

## Pass 1 — Fit-check probe (`no_alloc=1`, `mmap=false`)

Identical to the mmap run's probe. No weight bytes are loaded; only tensor metadata structs are registered. Buffer sizes are reported as 0 MiB — correctly, since `no_alloc=1` skips all real allocation. A full dry-run context is constructed with all three buffers (output, KV, compute) to measure sizes:

```
sched_reserve: CPU compute buffer size = 827.02 MiB

common_memory_breakdown_print: | memory breakdown [MiB] | total   free   self   model   context   compute   unaccounted |
common_memory_breakdown_print: |   - Host               |                5945 =  542 +    4576 +     827                |
common_memory_breakdown_print: |   - CPU_REPACK         |                6387 = 6387 +       0 +       0                |

common_params_fit_impl: projected to use 5945 MiB of host memory vs. 15659 MiB of total host memory
common_params_fit_impl: will leave 9713 >= 1024 MiB of system memory, no changes needed
common_fit_params: successfully fit params to free device memory
common_fit_params: fitting params to free memory took 1.79 seconds
```

The same accounting bug from the mmap run is present here: the CPU_REPACK bucket (6387 MiB) is printed but excluded from the `5945 vs 15659` comparison. The fit-checker reports 9713 MiB of slack; the real slack is approximately 3327 MiB.

```
Reported:  15659 − 5945              =  9713 MiB spare   ← excludes CPU_REPACK
Real:      15659 − (5945 + 6387)     =  3327 MiB spare   ← correct total
```

The fit-check passes and `n_ctx` is left at 262144. No shrinkage is attempted.

---

## Pass 2 — Actual load (`no_alloc=0`, `mmap=false`)

With no mmap, there is no virtual-address shortcut. All weight bytes must be read from disk into real, malloc'd RAM before inference can begin.

### Step 1 — Two buffers, two disk reads

```
load_tensors: loading model tensors, this can take a while... (mmap = false, direct_io = false)

done_getting_tensors: tensor 'token_embd.weight' (q4_0) (and 345 others) cannot be used with
                       preferred buffer type CPU_REPACK, using CPU instead

load_tensors: Weights: Following the no-mmap path, where the one big buffer is allocated for
              all tensors going to this backend.
load_tensors: Weights: Following the no-mmap path, where the one big buffer is allocated for
              all tensors going to this backend.

load_tensors:          CPU model buffer size =   542.94 MiB
load_tensors:   CPU_REPACK model buffer size =  6387.19 MiB

load_tensors: loads all the data by reading from disk and memcpy's into buf   ← first read
load_all_data: no device found for buffer type CPU for async uploads

load_tensors: loads all the data by reading from disk and memcpy's into buf   ← second read
load_all_data: buffer type CPU_REPACK is not the default buffer type for device CPU for async uploads
```

Two separate sequential reads through the GGUF file — one per buffer:

| Read | Target buffer | Content | Size | Duration |
|------|--------------|---------|-----:|--------:|
| First | `CPU` | F32 norm tensors, non-repacked weights | 542.94 MiB | ~663 ms |
| Second | `CPU_REPACK` | All Q4_0 weight tensors, pre-repack | 6387.19 MiB | ~550 ms |

Both buffers are real, fully committed physical RAM by the end of the two reads. There is no lazy loading, no virtual-only period.

**Contrast with no-mmap:** In the mmap run, the non-repacked 542 MiB ended up in the `CPU_Mapped` buffer as virtual-only address space. Here, it is a real malloc'd and fully-read `CPU` buffer. The no-mmap run pays ~543 MiB more physical RAM for weights than the mmap run did.

### Step 2 — Repack

Immediately after the second read, the CPU_REPACK buffer is transformed in-place tensor by tensor. Same 329 tensors (all Q4_0 weight matrices across all 48 layers) are repacked to `q4_0_8x8`:

```
repack: repack tensor token_embd.weight        with q4_0_8x8
repack: repack tensor blk.0.attn_q.weight      with q4_0_8x8
repack: repack tensor blk.0.attn_k.weight      with q4_0_8x8
repack: repack tensor blk.0.attn_v.weight      with q4_0_8x8
repack: repack tensor blk.0.attn_output.weight with q4_0_8x8
repack: repack tensor blk.0.ffn_gate.weight    with q4_0_8x8
repack: repack tensor blk.0.ffn_up.weight      with q4_0_8x8
repack: repack tensor blk.0.ffn_down.weight    with q4_0_8x8
... (repeats for layers 1–47 — 8 full-attention layers skip attn_v)
repack: repack tensor blk.47.ffn_down.weight   with q4_0_8x8
```

Unlike the mmap run, there is no source mmap'd region to read from during repack — the source data is already resident in the CPU_REPACK buffer, so this step only transforms in-place. No additional allocation is needed.

Repack duration: approximately 10.9 seconds (timestamps 0.04.409 → 0.15.405).

### Memory state after load completes

```
Component                    Physical RAM     Virtual
──────────────────────────────────────────────────────
Weights (CPU buffer)          542.94 MiB      542.94 MiB   F32 norms, misc — read from disk
Weights (CPU_REPACK buffer)  6387.19 MiB     6387.19 MiB   Q4_0 tensors, repacked — read from disk
Process/OS baseline            ~200 MiB        ~200 MiB
──────────────────────────────────────────────────────
After load only              ~7130 MiB       ~7130 MiB

Compare to mmap run after load:
  mmap run physical RSS      ~6387 MiB       ~6590 MiB     (CPU_Mapped is virtual-only)
  Difference                  +543 MiB                     ← no-mmap pays extra for the CPU buffer
```

No mmap pages, no evictable regions. All weight bytes are fully resident and irrecoverable by the OS.

### Step 3 — Context creation begins, KV cache requested

```
llama_context: n_ctx         = 262144
llama_context: n_ctx_seq     = 262144
llama_context:        CPU  output buffer size =     1.00 MiB
llama_kv_cache_iswa: creating non-SWA KV cache, size = 262144 cells
llama_kv_cache: layer   5: dev = CPU   ← full-attention layer
llama_kv_cache: layer  11: dev = CPU
llama_kv_cache: layer  17: dev = CPU
...  (8 full-attention layers total)
llama_kv_cache:        CPU KV buffer size =  4096.00 MiB
                                                              ← log stops here
```

Identical to the mmap run. The non-SWA KV cache is computed as:

```
size = 2 × n_full_attn_layers × n_embd_k_gqa × n_ctx × sizeof(f16)
     = 2 × 8 × 512 × 262144 × 2
     = 4096 MiB
```

At this point, the committed physical RAM budget is:

```
Weights (CPU + CPU_REPACK):   6930 MiB   ← already paid, irrecoverable
Output buffer:                   1 MiB
KV non-SWA malloc requested:  4096 MiB
──────────────────────────────────────
Total at OOM point:          ~11027 MiB

Still pending (never reached):
  SWA KV cache:               ~480 MiB
  Compute buffer:              827 MiB
```

The log ends here. No SWA KV cache line, no sched_reserve, no warmup — identical termination point to the mmap run.

---

## Why no-mmap and mmap die at the same place

In the 70B IQ1_S case, no-mmap OOM'd *during weight loading* — it tried to `malloc(14 GB)` and read the entire file upfront, running out of memory before context creation even began. mmap rescued it by keeping 14 GB as virtual-only address space.

Here, the weights are never the bottleneck:

```
no-mmap weight RAM:     542 + 6387 = 6930 MiB   ← fits comfortably in 15659 MiB
mmap weight RAM:              6387 = 6387 MiB   ← also fits, with ~543 MiB to spare
```

Both runs clear the weight-loading phase. The failure mode is `n_ctx=262144` forcing a 4096 MiB non-SWA KV cache malloc on top of already-committed weight RAM. mmap saves 543 MiB versus no-mmap (the CPU_Mapped tensors stay virtual), but a 543 MiB margin makes no difference against a 4096 MiB single allocation.

```
no-mmap: 6930 MiB weights committed → then 4096 MiB KV malloc → OOM
mmap:    6387 MiB weights committed → then 4096 MiB KV malloc → OOM
```

Both paths, same result. The mmap/no-mmap distinction was irrelevant to the outcome.

---

## Key numbers: mmap vs no-mmap vs 70B reference

| | 70B IQ1_S no-mmap (doc) | 12B Q4_0 mmap | 12B Q4_0 no-mmap |
|---|---|---|---|
| File size | — | 6.24 GiB | 6.24 GiB |
| Weight RAM at context creation | 7741 MiB (climbing, OOM'd) | ~6387 MiB physical | ~6930 MiB physical |
| Weight loading outcome | ❌ OOM during load (layer 42) | ✅ Load completes | ✅ Load completes |
| KV cache size requested | — | 4096 MiB | 4096 MiB |
| OOM trigger | Weight loading | KV cache malloc | KV cache malloc |
| mmap benefit | Rescues the run | Saves 543 MiB vs no-mmap | n/a |
| mmap benefit meaningful? | ✅ Yes — decisive | ❌ No — insufficient margin | n/a |
| Load time (weights + repack) | — | ~12s | ~12s |

---

## Suggested next steps

1. **Cap `n_ctx`** explicitly (e.g. `-c 4096`). The default 262144 produces a 4096 MiB non-SWA KV buffer alone. At `-c 4096`, that buffer drops to ~64 MiB — the run would complete in either mmap or no-mmap mode.
2. **Run with `-c 4096` in both mmap and no-mmap modes** to confirm load completes and observe whether the ~543 MiB weight-RAM difference is visible in RSS measurements — a clean controlled test for your write-up.
3. **Flag the fit-checker bug** (CPU_REPACK excluded from the Host vs total comparison) as present in both runs, not just mmap — it is a property of the fit-checker's logic, independent of the load strategy.