# Loading a 12B Q4_0 GGUF with mmap — How It Dies Anyway

A walkthrough of `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` (file type Q4_0, 6.24 GiB) loaded with `mmap=true`. Unlike the 70B IQ1_S case, mmap does **not** save this run — the load is OOM-killed mid-way through KV cache allocation, despite the pre-flight fit-checker reporting "successfully fit params."

---

## Summary of the two passes

| Pass | Purpose | `no_alloc` | `mmap` | n_ctx | Tensors repacked | Reported host estimate | How it ended |
|------|---------|:---------:|:------:|------:|------------------:|------------------------:|--------------|
| **1 — Fit-check probe** | Budget projection | `1` | `false` | 262144 | n/a (estimate only) | **5945 MiB** vs. 15659 MiB total → "fits, 9713 MiB to spare" | ✅ Passes — incorrectly |
| **2 — Actual load** | Real tensor read + repack | `0` | `true` | 262144 | **336 of 346** weight tensors | — | ❌ Dies — log stops mid-KV-cache alloc |

The fit-check's "pass" in Pass 1 is the root problem: it understates real memory use by leaving an entire 6.4 GB bucket out of its own comparison.

---

## Pass 1 — Fit-check probe (`no_alloc=1`, `mmap=false`)

No weight bytes are loaded — just tensor metadata and a sizing pass. The breakdown printed at the end:

```
common_memory_breakdown_print: | memory breakdown [MiB] | total free self model context compute unaccounted |
common_memory_breakdown_print: |   - Host               |                 5945 =   542 +    4576 +     827  |
common_memory_breakdown_print: |   - CPU_REPACK         |                 6387 =  6387 +       0 +       0   |

common_params_fit_impl: projected to use 5945 MiB of host memory vs. 15659 MiB of total host memory
common_params_fit_impl: will leave 9713 >= 1024 MiB of system memory, no changes needed
common_fit_params: successfully fit params to free device memory
```

```
Host bucket:        542 (baseline) + 4576 (KV caches) + 827 (compute) = 5945 MiB
CPU_REPACK bucket:   6387 MiB                                          ← never added to the 5945 vs 15659 check
```

**There is no GPU in this run** (`warning: no usable GPU found` — line 1). `CPU_REPACK` is not separate hardware; it's a SIMD-friendly tensor layout living in the same physical RAM as `Host`. The fit-checker compares only the `Host` figure against total system memory, so it thinks it has **9713 MiB** of slack when the real slack — once CPU_REPACK is counted — is closer to **3327 MiB**.

```
Real projected total:  5945 + 6387 = 12332 MiB
Total host memory:     15659 MiB
Real slack:            ~3327 MiB   (not 9713 MiB as reported)
```

---

## Pass 2 — Actual load (`no_alloc=0`, `mmap=true`)

### Step 1 — Almost everything gets repacked, not just a handful of tensors

```
load_tensors: loading model tensors, this can take a while... (mmap = true, direct_io = false)
done_getting_tensors: tensor 'token_embd.weight' (q4_0) (and 345 others) cannot be used with
                       preferred buffer type CPU_REPACK, using CPU instead
load_tensors: Weights: Following the mmap path, where the mmap pages are registered with the GPU driver.
load_tensors: Weights: Following the no-mmap path, where the one big buffer is allocated for all
              tensors going to this backend.
load_tensors:   CPU_Mapped model buffer size =  6390.13 MiB
load_tensors:   CPU_REPACK model buffer size =  6387.19 MiB

repack: repack tensor token_embd.weight        with q4_0_8x8
repack: repack tensor blk.0.attn_q.weight      with q4_0_8x8
repack: repack tensor blk.0.attn_k.weight      with q4_0_8x8
repack: repack tensor blk.0.attn_v.weight      with q4_0_8x8
repack: repack tensor blk.0.attn_output.weight with q4_0_8x8
repack: repack tensor blk.0.ffn_gate.weight    with q4_0_8x8
repack: repack tensor blk.0.ffn_up.weight      with q4_0_8x8
repack: repack tensor blk.0.ffn_down.weight    with q4_0_8x8
... (repeats for all 48 layers — q, k, v, output, gate, up, down every time)
repack: repack tensor blk.47.ffn_down.weight   with q4_0_8x8
```

In the 70B IQ1_S doc, only **81 of ~640** tensors (`attn_v` + `output.weight`) needed repacking — a small slice, so mmap covered the rest and stayed lazy. Here, **336 of 346** tensors get repacked, because Q4_0 has broad SIMD-repack kernel coverage across nearly every tensor type. mmap is on, but it barely matters: almost the whole model bypasses the lazy path.

```
RAM cost of this step:
  CPU_Mapped (virtual, mmap):     6390 MiB  — but every byte gets READ to repack it,
                                                so the whole file streams through page cache anyway
  CPU_REPACK (real, malloc'd):    6387 MiB  — a second, full, physical copy of nearly the entire model
```

For a window during load, the file's bytes effectively exist **twice**: once moving through mmap'd/page-cache memory as they're read, once as the freshly repacked heap copy.

### Step 2 — Context creation begins, KV cache requested

```
llama_context: n_ctx         = 262144
llama_context: n_ctx_seq     = 262144
llama_context:        CPU  output buffer size =     1.00 MiB
llama_kv_cache_iswa: creating non-SWA KV cache, size = 262144 cells
llama_kv_cache: layer   5: dev = CPU   (full-attention layer)
llama_kv_cache: layer  11: dev = CPU
llama_kv_cache: layer  17: dev = CPU
...  (8 full-attention layers total — the rest are "filtered", i.e. SWA-only)
llama_kv_cache:        CPU KV buffer size =  4096.00 MiB
```

```
size = 2 × n_full_attn_layers × n_embd_k_gqa × n_ctx × sizeof(f16)
     = 2 × 8 × 512 × 262144 × 2
     = 4096 MiB
```

One contiguous `malloc`, requested at full `n_ctx = 262144` — the model's training context length, not something explicitly requested. This single buffer alone is 4 GiB.

### Step 3 — Log ends here

```
llama_kv_cache:        CPU KV buffer size =  4096.00 MiB
                                                              ← log stops, no further lines
```

No SWA KV cache allocation (480 MiB, expected next), no `sched_reserve` compute buffer (827 MiB, expected after that), no warmup. The process dies right after — or during — this 4 GiB malloc, with the repack-phase memory spike having already eaten most of the real margin calculated above.

---

## Why mmap didn't save this run

```
70B IQ1_S (doc):  81/640 tensors repacked  → mmap covers the rest → stays lazy → fits in 16 GB
12B Q4_0 (this):  336/346 tensors repacked → mmap covers almost nothing → full file
                  effectively read+duplicated during load → margin gone before KV cache
                  is even requested
```

The tradeoff described in the original doc — "mmap is slower on first access but uses a fraction of the physical RAM" — assumes most tensors stay mmap'd and lazy. When the repack set covers nearly the whole model (as it does for broadly-supported quant types like Q4_0), that assumption breaks down: mmap is present but inert, and the run behaves much closer to the no-mmap case, just reached through a different code path.

---

## Key numbers side by side

| | 70B IQ1_S (doc) | 12B Q4_0 (this run) |
|---|---|---|
| File size | — | 6.24 GiB |
| Tensors repacked | 81 of ~640 | 336 of 346 |
| CPU_REPACK buffer | not the bottleneck | 6387 MiB (real, malloc'd) |
| Fit-check verdict | correctly predicts failure, proceeds anyway | **incorrectly predicts success** (CPU_REPACK omitted from comparison) |
| Reported slack | n/a | 9713 MiB (claimed) vs. ~3327 MiB (real) |
| Requested n_ctx | reduced during probing | 262144 (full training context, default) |
| KV buffer at point of death | — | 4096 MiB (non-SWA cache alone) |
| Outcome | mmap rescues the load | OOM — log ends mid-KV-cache alloc |

---

## Suggested next steps

1. **Cap `n_ctx` explicitly** (e.g. `-c 4096` or `-c 8192`) — 262144 is the model's max training context, not a requirement, and it alone accounts for ~4.5 GiB of KV cache.
2. **Disable CPU_REPACK** for a test run to confirm mmap's lazy-loading behavior in isolation, without the repack-everything tax.
3. **Check `dmesg` / `journalctl -k`** for the OOM-killer's reported RSS at time of kill, to confirm the death point lines up with the KV cache malloc rather than something later that just didn't get logged.
4. Flag the fit-checker accounting gap (CPU_REPACK excluded from the Host-vs-total comparison on no-GPU systems) as worth raising upstream if you're testing a recent llama.cpp build — it's a real pre-flight estimation bug, not just a hardware-mismatch quirk.
