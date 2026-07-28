# llama.cpp CPU Inference: Memory & mmap Behavior Analysis

Analysis of three server-log captures from CPU-only llama.cpp runs of Gemma-4 variants, focused on the `-fit` auto-sizing mechanism, mmap behavior, and CPU tensor repacking.

**System context (all runs):** no GPU available, CPU-only build, ~15659 MiB (≈15.3 GiB) total host RAM.

---

## Run 1 — Gemma-4-12B-It (dense, IQ4_NL)

| | |
|---|---|
| File | `gemma-4-12b-it-IQ4_NL.gguf` |
| Params | 11.91 B, 48 layers |
| Quantization | IQ4_NL, 4.5 bpw, uniform |
| File size | 6.24 GiB |

**Fit pass:** dry run (`mmap=false`, `no_alloc=1`) projected 5945 MiB host use vs. 15659 MiB total → **9713 MiB headroom, no changes needed**. Ran in 1.98s.

**Real load (`mmap=true`):**
- `CPU_Mapped` buffer: 6390.13 MiB (≈ full file)
- `CPU_REPACK` buffer: 6387.19 MiB — **321 of 667 tensors** repacked (almost all the `iq4_nl` weight tensors; only `f32` norms/biases and the one `q4_K` tensor fell back to plain CPU)
- KV cache: 4096 MiB (non-SWA, 8 global-attention layers, full 262144-token context) + 480 MiB (SWA, 40 layers) = 4576 MiB
- Compute buffer: 827 MiB

**Result:** Loaded cleanly in ~24s (up to KV cache allocation; log ends there, no server-ready line captured). No errors, no parameter adjustments, ample memory margin throughout.

---

## Run 2 — Gemma-4-26B-A4B-It (MoE, IQ2_XXS mixed)

| | |
|---|---|
| File | `gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf` |
| Params | 26B total / ~4B active (128 experts, 8 used per token), 30 layers |
| Quantization | Mixed: f32, q8_0, q4_K, q5_K, q6_K, iq2_xxs, iq2_s, iq4_nl |
| File size | 9.23 GiB (3.14 bpw avg) |

**Fit pass:** projected 11618 MiB host + 4479 MiB CPU_REPACK vs. 15659 MiB total → **4041 MiB headroom, no changes needed**. Much tighter margin than Run 1.

**Real load (`mmap=true`):**
- `CPU_Mapped` buffer: 9447.72 MiB (**entire file** is mmap'd, confirmed by matching the file size almost exactly)
- `CPU_REPACK` buffer: 4479.75 MiB — only **26 of 658 tensors** repacked (the small subset in `iq4_nl` format). The bulk of the model — all MoE expert weights (`iq2_xxs`/`iq2_s`), `q5_K`/`q6_K`/`q8_0` tensors, and all `f32` norms — stayed in the plain mmap'd buffer, since CPU_REPACK doesn't support those quant types.
- KV cache: 5120 MiB (non-SWA) + 300 MiB (SWA) = 5420 MiB — matches the dry-run projection to the MiB
- Compute buffer: 834.52 MiB

**Observed stalls (likely memory-pressure signatures):**
- ~4.6s pause immediately after the 5120 MiB KV buffer is logged as allocated, before the next line prints — consistent with page-fault/zero-fill cost of a large fresh allocation on a nearly-full system. The much smaller 300 MiB SWA buffer shows a proportionally smaller ~0.3s gap.
- ~6.7s for the mandatory "warm-up" empty forward pass.
- ~7.6s **completely unlogged** gap between "initializing slots" and the next log line.

**Result:** Completed startup (~43s) and served one real inference request — 17 prompt tokens, prompt eval at 403 ms/token (2.48 tok/s). Total time to first response: ~50s. Slow, but functional — no crash.

**Peak effective memory footprint:** mmap'd file (9447 MiB) + repack overhead (4480 MiB) + KV (5420 MiB) + compute (834 MiB) ≈ **~20.2 GiB**, on a 15659 MiB system — likely relying on the repacked tensors' source pages being reclaimed/dropped after conversion.

---

## Run 3 — Gemma-4-31B-It (dense, IQ4_NL)

| | |
|---|---|
| File | `gemma-4-31B-it-IQ4_NL.gguf` |
| Params | 30.70 B, 60 layers |
| Quantization | IQ4_NL, 4.5 bpw, uniform |
| File size | 16.09 GiB |

**Fit pass — first trial (full n_ctx = 262144):**
- Host: 761 + 21680 (context/KV) + 868 (compute) = **23309 MiB**
- CPU_REPACK: **16466 MiB** (separate)
- Explicit failure: `cannot meet free memory target of 1024 MiB, need to reduce device memory by 8673 MiB`

**Fit pass — second trial (n_ctx reduced to 4096):**
- Host: 761 + 1520 + 533 = **2814 MiB**
- CPU_REPACK: still **16466 MiB** (fixed by model size, independent of context)
- Accepted: `successfully fit params to free device memory`

This is the only one of the three runs where `-fit` actually changed a parameter — cutting the context window 64x (262144 → 4096) to make the "Host" memory figure fit.

### Key finding: CPU_REPACK appears to be excluded from the fit's memory check

In all three runs, the fit decision only ever compares the **Host** row against total system memory — the separate **CPU_REPACK** row is never added into that comparison. In Runs 1–2 this didn't matter because CPU_REPACK was small relative to headroom. In Run 3 it does:

- Real memory need ≈ CPU_Mapped (16472 MiB) + CPU_REPACK (16466 MiB) ≈ **32.9 GiB**
- Reported total system memory: **15659 MiB (≈15.3 GiB)**
- The fit logic judged this "successfully fit" based solely on the 2814 MiB Host figure, never weighing the 16466 MiB CPU_REPACK pool against the same budget.

This looks like a gap in `common_params_fit_impl`'s accounting rather than intended behavior, worth checking directly against the llama.cpp source.

### What the real load shows

Weight loading with `mmap=true` proceeds normally — individual `repack tensor` operations complete in tens of milliseconds each — all the way through layer 40 of 60:

```
0.41.686.254  repack tensor blk.40.ffn_up.weight   with iq4_nl_8x8
0.49.687.916  repack tensor blk.40.ffn_down.weight with iq4_nl_8x8   ← 8.0s stall
```

A single tensor conversion that should take milliseconds instead takes **8 seconds** — and this is the **last line in the log file**. No KV cache allocation, no server-ready message, nothing further. At the cutoff point, roughly 278 of ~410 repackable tensors had been converted, meaning both the mmap'd source data and the growing repacked copy were substantially resident simultaneously — consistent with the system crossing into severe page-reclaim or swap territory right as the log ends.

**Result:** Unclear/likely failure. The log does not confirm a clean completion, OOM kill, or crash — it simply stops mid-operation with a large, anomalous stall immediately beforehand. Correlating this timestamp against `dmesg` (OOM killer) or swap/RSS telemetry from the same run would confirm what actually happened.

---

## Cross-run summary

| | Run 1 (12B) | Run 2 (26B-A4B) | Run 3 (31B) |
|---|---|---|---|
| File size | 6.24 GiB | 9.23 GiB | 16.09 GiB |
| Fit outcome | no change | no change | **n_ctx cut 262144 → 4096** |
| Host margin projected | 9713 MiB | 4041 MiB | 2814 MiB (Host only) |
| CPU_REPACK size | 6387 MiB | 4480 MiB | 16466 MiB |
| Tensors repacked | 321 / 667 | 26 / 658 | in progress (~278 / ~410) |
| Mapped + repack vs. total RAM | fits comfortably | ~20.2 GiB vs 15.7 GiB (tight) | ~32.9 GiB vs 15.7 GiB (**far over**) |
| Outcome | loaded cleanly | loaded + served 1 request (slow) | stalled mid-repack, log ends abruptly |

**Overall takeaway:** the `-fit` mechanism's memory projections track actual KV-cache and Host-buffer sizes very accurately across all three runs — but it does not appear to weigh the CPU_REPACK backend's memory cost against the same system-memory budget it uses for everything else. This is invisible when CPU_REPACK is small relative to headroom (Runs 1–2), but becomes a likely correctness gap once CPU_REPACK's absolute size grows large relative to total system memory (Run 3), where the escalating per-tensor repack latency observed right at the end of the log is consistent with the process running headlong into a memory ceiling the fit logic didn't account for.