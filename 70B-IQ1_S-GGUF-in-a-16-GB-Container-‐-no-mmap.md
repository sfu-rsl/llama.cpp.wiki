# Loading a 70B IQ1_S GGUF in a 16 GB Container — Why It OOMs

A walkthrough of three load passes in `llama.cpp`: two `no_alloc=1` fit probes and one real `no_alloc=0` load. The model is a ~70.55 B Llama, Unsloth-quantized to mostly `IQ1_S` / `IQ1_M` / `IQ2_XXS`. The container cap is **16 GB**.

## Summary of the three passes

| Pass | Purpose | `no_alloc` | `n_ctx` | KV cache | Model | Compute | **Host total** | Free | How it ended |
|------|---------|:---------:|:-------:|---------:|------:|--------:|---------------:|-----:|--------------|
| **1 — First probe** | Fit check | `1` | 131072 | 40960 | 13983 | 466 | **55409 MiB** | 7937 | Fit check fails — 48496 MiB short → shrink context and retry |
| **2 — Second probe** | Fit check, reduced ctx | `1` | 4096 | 1280 | 13983 | 282 | **15545 MiB** | 7937 | Fit check fails — still over → gives up shrinking, proceeds to load anyway |
| **3 — Actual load** | Real tensor read | `0` | 4096 | 1280 | 13983 | 282 | **15276 MiB** (virtual) | — | **SIGKILL (OOM killer)** at `read-7689MB`, tensor `blk.42.attn_output.weight`, RSS 7741.8 MB |

All figures in MiB. `CPU_REPACK` adds a separate 1128 MiB in every pass.

---

## Common load sequence

Both probes and the real load share the same front-end steps before they diverge:

```
GGUF header read
  → metadata dump
  → tokenizer load
  → model hparams printed
  → layer device assignment
  → tensor metadata registration (create_tensor)
  → done_getting_tensors
  → llama_context constructed
  → KV cache created
  → backend enumeration
```

Reference values from the header / metadata / model-info reads:

```
llama_model_loader: loaded meta data with 36 key-value pairs and 724 tensors
- kv  35: quantize.imatrix.chunks_count = 689
- type iq1_s: 238 tensors

print_info: arch = llama
print_info: n_layer = 80
print_info: n_embd = 8192
print_info: model params = 70.55 B

load_tensors: layer 0..80 assigned to device CPU, is_swa = 0
```

---

## Pass 1 — First fit probe (`no_alloc=1`, `n_ctx=131072`)

KV cache and scratch reserve:

```
llama_kv_cache: size = 40960.00 MiB (131072 cells, 80 layers)
K (f16): 20480.00 MiB, V (f16): 20480.00 MiB
CPU compute buffer size = 466.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=69.2 MB  Virt=157.2 MB
[MEMCHECK @ post-scratch-alloc] RSS=77.4 MB  Virt=279.7 MB
```

Because this is the `no_alloc=1` probe, the KV cache allocates a dummy zero-size buffer — **40960 MiB is the reported size, not committed RAM.**

```
common_memory_breakdown_print: | memory breakdown [MiB] | total  free    self  model   context  compute  unaccounted |
  - Host        |  55409 = 13983 + 40960 + 466 |
  - CPU_REPACK  |   1128 =  1128 +     0 +   0  |
```

**7937 MiB available vs 55409 MiB needed → 48496 MiB short.** The only lever it controls is context, so it shrinks `n_ctx` and retries — it can't shrink the weights (13983) or compute buffers (466).

## Pass 2 — Second fit probe (`no_alloc=1`, `n_ctx=4096`)

```
llama_kv_cache: size = 1280.00 MiB (4096 cells, 80 layers)
CPU compute buffer size = 282.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=76.4 MB  Virt=164.1 MB
[MEMCHECK @ post-scratch-alloc] RSS=78.5 MB  Virt=275.7 MB
```

```
common_memory_breakdown_print: | memory breakdown [MiB] | total  free    self  model   context  compute  unaccounted |
  - Host        |  15545 = 13983 + 1280 + 282 |
  - CPU_REPACK  |   1128 =  1128 +    0 +   0  |
```

Reducing context dropped KV cache from 40960 → 1280, but the weights stay at 13983, so the total is still **15545 MiB > 7937 MiB**. The fit check fails entirely:

```
failed to fit params to free device memory: was unable to fit model into system memory by reducing context, abort
```

Despite the word "abort", **it does not abort the program** — it just stops trying to fit and proceeds with the load.

## Pass 3 — Actual tensor load (`no_alloc=0`, `mmap=false`)

```
print_info: no_alloc = 0
load_tensors: loading model tensors (mmap = false, direct_io = false)
```

**Buffer allocation.** Two buffer kinds:
- **CPU buffer** — tensors stored exactly as in the file, used as-is during compute.
- **CPU_REPACK buffer** — same data rearranged into a SIMD-friendly layout. Only certain quant types are supported, so only 2 of 724 tensors qualify — the rest are the aggressive `IQ1_S`/`IQ1_M`/`IQ2_XXS` types the repacking code doesn't handle.

```
[MEMCHECK @ pre-buffer-alloc]  RSS=76.8 MB  Virt=164.1 MB
[MEMCHECK @ post-buffer-alloc] RSS=78.8 MB  Virt=14147.3 MB

[MEMCHECK @ pre-buffer-alloc]  RSS=78.8 MB  Virt=14147.3 MB
[MEMCHECK @ post-buffer-alloc] RSS=80.8 MB  Virt=15276.1 MB

CPU model buffer size    = 13983.20 MiB
CPU_REPACK model buffer size = 1128.88 MiB
```

One giant `malloc` for all weights: the OS hands out **~15.1 GB of virtual address space immediately**, but commits no physical RAM until pages are actually written. That's why RSS stays ~80 MB here and only climbs once tensor bytes get copied in.

**Disk reads start** — pages get touched for the first time, RSS climbs:

```
[MEMCHECK @ pre-load-all-data] RSS=80.8 MB  Virt=15276.1 MB
load_tensors: reads from disk and memcpy's into buf

read-606MB:   RSS=588.8 MB    ← layer ~0-1
read-1062MB:  RSS=1096.8 MB   ← layer ~2
read-1545MB:  RSS=1580.8 MB   ← layer ~5
read-2053MB:  RSS=2120.8 MB   ← layer ~8
read-2587MB:  RSS=2622.8 MB   ← layer ~10
read-3077MB:  RSS=3112.8 MB   ← layer ~13
read-3600MB:  RSS=3662.8 MB   ← layer ~17
read-4135MB:  RSS=4169.9 MB   ← layer ~20
read-4626MB:  RSS=4660.8 MB   ← layer ~23
read-5160MB:  RSS=5195.1 MB   ← layer ~26
read-5651MB:  RSS=5686.8 MB   ← layer ~29
read-6185MB:  RSS=6220.2 MB   ← layer ~32
read-6676MB:  RSS=6712.8 MB   ← layer ~35
read-7181MB:  RSS=7246.8 MB   ← layer ~39
read-7689MB:  RSS=7741.8 MB   ← layer ~42

read-7689MB tensor=blk.42.attn_output.weight   RSS=7741.8 MB
[silence]
```

The process just stops. That silence is the **kernel OOM killer**: the container hit 16 GB, the kernel picked the biggest process and sent `SIGKILL`. SIGKILL can't be caught, so no cleanup runs and no final log lines appear.

**RSS at the moment of death (~9.5 GB):**

| Component | Size |
|-----------|------|
| Weights read so far | ~7.7 GB |
| KV cache | 1.28 GB |
| Compute scratch | 282 MB |
| OS / process overhead | ~200 MB |
| **Total RSS** | **~9.5 GB** |

But the virtual reservation was 15.3 GB and the OS was already committing those pages — so the container's 16 GB ceiling was reached before the load finished.

---

## Why `mmap` would have worked

With `--no-mmap`, the run did one giant `malloc(14GB)` and tried to read the **entire** file into RAM before inference — hitting the 16 GB limit halfway through.

With `mmap`, the OS manages weight pages lazily: it loads from disk only what the current computation needs and evicts pages under memory pressure. The model fits because **not all 14 GB needs to be resident at once.**
