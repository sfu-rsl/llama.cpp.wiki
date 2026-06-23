# llama.cpp Load Sequence — 70B IQ1_S

## Overview

Three passes happen before inference: two dry-run probes (no_alloc=1) to find a fitting context size, then the real load. The process OOMs during the real load without `--mmap`.

---

## Pass 1 — Full context probe (131072 tokens)

Reads GGUF metadata, assigns all 81 layers to CPU, constructs a dummy context with `no_alloc=1` — no real RAM committed yet.

**Memory estimate:**

| Component     | MiB   |
|---------------|-------|
| Model weights | 13983 |
| KV cache      | 40960 |
| Compute       | 466   |
| **Total need**| **55409** |
| Available     | 7937  |
| **Shortfall** | **48496** |

KV cache is the only tunable knob — weights and compute buffers are fixed. Retry with reduced context.

---

## Pass 2 — Reduced context probe (4096 tokens)

Same dry run with `n_ctx=4096`.

**Memory estimate:**

| Component     | MiB   |
|---------------|-------|
| Model weights | 13983 |
| KV cache      | 1280  |
| Compute       | 282   |
| **Total need**| **15545** |
| Available     | 7937  |
| **Shortfall** | **7608** |

Still doesn't fit. llama.cpp logs:
```
failed to fit params to free device memory: was unable to fit model into system memory by reducing context, abort
```
…but *doesn't* actually abort. Proceeds to real load anyway.

---

## Pass 3 — Actual load (no_alloc=0)

### Buffer allocation

Two CPU buffers are allocated:

- **CPU** — tensors stored as-is from the file, used directly during compute
- **CPU_REPACK** — same data, rearranged for SIMD efficiency

Only 2 of 724 tensors land in CPU_REPACK because repacking only supports certain quant types. This model is mostly IQ1_S/IQ1_M/IQ2_XXS — none of which are supported.

```
CPU model buffer size     = 13983.20 MiB   (virtual only, RSS ~80 MB)
CPU_REPACK model buffer size =  1128.88 MiB
```

Virtual reservation jumps to ~15.3 GB immediately; RSS stays low until disk reads begin touching pages.

### Tensor reads — RSS climbs as pages are faulted in

| Read from disk | RSS       | ~Layer |
|----------------|-----------|--------|
| 606 MB         | 589 MB    | 0–1    |
| 1062 MB        | 1097 MB   | 2      |
| 2053 MB        | 2121 MB   | 8      |
| 4135 MB        | 4170 MB   | 20     |
| 6185 MB        | 6220 MB   | 32     |
| 7689 MB        | 7742 MB   | 42     |
| *silence*      |           |        |

Process killed by kernel OOM at ~layer 42.

### Why it died

At time of kill:

| Component      | ~MiB |
|----------------|------|
| Weights read   | 7700 |
| KV cache       | 1280 |
| Compute        | 282  |
| OS overhead    | ~200 |
| **RSS total**  | **~9460** |

Virtual reservation was 15.3 GB. The OS had already started committing those pages. Container hit its 16 GB hard limit → SIGKILL → no cleanup, no final log lines.

---

## Fix: use `--mmap`

Without `--mmap`, llama.cpp does one `malloc(14 GB)` and reads the whole file into RAM before inference starts.

With `--mmap`, the OS manages weight pages lazily — loads from disk only what the current computation needs, evicts under pressure. The full 14 GB never needs to be resident simultaneously.
