<html><head></head><body><h1>llama.cpp CPU Inference: Memory &amp; mmap Behavior Analysis</h1>
<p>Analysis of three server-log captures from CPU-only llama.cpp runs of Gemma-4 variants, focused on the <code>-fit</code> auto-sizing mechanism, mmap behavior, and CPU tensor repacking.</p>
<p><strong>System context (all runs):</strong> no GPU available, CPU-only build, ~15659 MiB (≈15.3 GiB) total host RAM.</p>
<hr>
<h2>Run 1 — Gemma-4-12B-It (dense, IQ4_NL)</h2>

  |  
-- | --
File | gemma-4-12b-it-IQ4_NL.gguf
Params | 11.91 B, 48 layers
Quantization | IQ4_NL, 4.5 bpw, uniform
File size | 6.24 GiB


<p><strong>Overall takeaway:</strong> the <code>-fit</code> mechanism's memory projections track actual KV-cache and Host-buffer sizes very accurately across all three runs — but it does not appear to weigh the CPU_REPACK backend's memory cost against the same system-memory budget it uses for everything else. This is invisible when CPU_REPACK is small relative to headroom (Runs 1–2), but becomes a likely correctness gap once CPU_REPACK's absolute size grows large relative to total system memory (Run 3), where the escalating per-tensor repack latency observed right at the end of the log is consistent with the process running headlong into a memory ceiling the fit logic didn't account for.</p></body></html>