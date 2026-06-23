<html><head></head><body><h1>llama.cpp Load Sequence — 70B IQ1_S</h1>
<h2>Overview</h2>
<p>Three passes happen before inference: two dry-run probes (no_alloc=1) to find a fitting context size, then the real load. The process OOMs during the real load without <code>--mmap</code>.</p>
<hr>
<h2>Pass 1 — Full context probe (131072 tokens)</h2>
<p>Reads GGUF metadata, assigns all 81 layers to CPU, constructs a dummy context with <code>no_alloc=1</code> — no real RAM committed yet.</p>
<p><strong>Memory estimate:</strong></p>

Component | MiB
-- | --
Model weights | 13983
KV cache | 40960
Compute | 466
Total need | 55409
Available | 7937
Shortfall | 48496


<p>Virtual reservation was 15.3 GB. The OS had already started committing those pages. Container hit its 16 GB hard limit → SIGKILL → no cleanup, no final log lines.</p>
<hr>
<h2>Fix: use <code>--mmap</code></h2>
<p>Without <code>--mmap</code>, llama.cpp does one <code>malloc(14 GB)</code> and reads the whole file into RAM before inference starts.</p>
<p>With <code>--mmap</code>, the OS manages weight pages lazily — loads from disk only what the current computation needs, evicts under pressure. The full 14 GB never needs to be resident simultaneously.</p></body></html>