<html><head></head><body><h1>LLaMA Model Load Analysis</h1>
<h2>1. GGUF Header Read</h2>
<pre><code>llama_model_loader: loaded meta data with 36 key-value pairs and 724 tensors
</code></pre>
<h2>2. Metadata Dump</h2>
<pre><code>- kv   0: general.architecture = llama
- kv   1: general.type = model
...
- kv  35: quantize.imatrix.chunks_count = 689
- type iq1_s: 238 tensors
</code></pre>
<h2>3. Tokenizer Load</h2>
<pre><code>init_tokenizer: initializing tokenizer for type 2
load: 0 unused tokens
load: control token: 128254...
load: control token: 128249...
</code></pre>
<h2>4. Model Info Print</h2>
<pre><code>print_info: arch    = llama
print_info: n_layer = 80
print_info: n_embd  = 8192
...
print_info: model params = 70.55 B
</code></pre>
<h2>5. Tensor Assignment</h2>
<pre><code>load_tensors: layer   0 assigned to device CPU, is_swa = 0
load_tensors: layer   1 assigned to device CPU, is_swa = 0
...
load_tensors: layer  80 assigned to device CPU, is_swa = 0
</code></pre>
<h2>6. Tensor Metadata Registration</h2>
<pre><code>create_tensor: loading tensor token_embd.weight
create_tensor: loading tensor output_norm.weight
...
create_tensor: loading tensor blk.79.ffn_up.weight
</code></pre>
<h2>7. Context Construction</h2>
<pre><code>llama_context: constructing llama_context
llama_context: n_ctx   = 131072
llama_context: n_batch = 2048
</code></pre>
<h2>8. KV Cache (Probe 1 — Full Context)</h2>
<pre><code>llama_kv_cache: size = 40960.00 MiB (131072 cells, 80 layers)
K (f16): 20480.00 MiB, V (f16): 20480.00 MiB
</code></pre>
<blockquote>
<p><strong>Note:</strong> Because this is a <code>no_alloc=1</code> probe run, this allocates a dummy zero-size buffer. The 40960 MiB is the <em>reported</em> size, not actual RAM committed.</p>
</blockquote>
<h3>Scratch Buffer Reserve</h3>
<pre><code>CPU compute buffer size = 466.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=69.2 MB   Virt=157.2 MB
[MEMCHECK @ post-scratch-alloc] RSS=77.4 MB   Virt=279.7 MB
</code></pre>
<blockquote>
<p>One giant <code>malloc</code> for all the weights. The OS hands out virtual address space immediately but commits no physical RAM until <code>load_all_data</code> writes tensor bytes into those pages. That's why RSS only starts climbing during tensor reads — that's when pages are touched for the first time and the OS backs them with real RAM.</p>
</blockquote>
<h3>Memory Breakdown — Probe 1</h3>
<pre><code>| memory breakdown [MiB] | total   free    self   model   context   compute   unaccounted |
|   - Host               |                55409 = 13983 +  40960  +    466                |
|   - CPU_REPACK         |                 1128 =  1128 +      0  +      0                |
</code></pre>
<p><strong>Result: fit check fails.</strong></p>
<ul>
<li>Available: 7937 MiB</li>
<li>Needed: 55409 MiB</li>
<li>Shortfall: <strong>48496 MiB</strong></li>
</ul>
<p>The only reducible component is the KV cache (40960 MiB). Weights (13983 MiB) and compute buffers (466 MiB) are fixed. The loader attempts to shrink context to reduce the KV cache.</p>
<hr>
<h2>9. Probe 2 — Reduced Context (4096 tokens)</h2>
<p>GGUF header → metadata → tokenizer → model hparams → layer device assignment → tensor metadata → <code>done_getting_tensors</code> → buffer sizes reported as 0 (<code>no_alloc=1</code>) → <code>llama_context</code> constructed → KV cache created → backend enumeration.</p>
<pre><code>llama_kv_cache: size = 1280.00 MiB (4096 cells, 80 layers)
CPU compute buffer size = 282.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=76.4 MB   Virt=164.1 MB
[MEMCHECK @ post-scratch-alloc] RSS=78.5 MB   Virt=275.7 MB
</code></pre>
<h3>Memory Breakdown — Probe 2</h3>
<pre><code>| memory breakdown [MiB] | total   free    self   model   context   compute   unaccounted |
|   - Host               |                15545 = 13983 +   1280  +    282                |
|   - CPU_REPACK         |                 1128 =  1128 +      0  +      0                |
</code></pre>
<p><strong>Result: fit check fails again.</strong></p>
<p>KV cache dropped from 40960 MiB → 1280 MiB, but weights remain at 13983 MiB. Total required (15545 MiB) still exceeds available (7937 MiB).</p>
<pre><code>failed to fit params to free device memory: was unable to fit model into system memory by reducing context, abort
</code></pre>
<blockquote>
<p>Despite the message, the program does <strong>not</strong> abort — it proceeds with the load anyway.</p>
</blockquote>
<hr>
<h2>10. Third Pass — Actual Load (<code>no_alloc = 0</code>)</h2>
<pre><code>print_info: no_alloc = 0
load_tensors: loading model tensors (mmap = false, direct_io = false)
</code></pre>
<h3>Buffer Allocation</h3>

Buffer | Purpose
-- | --
CPU | Tensors stored as-is from file; used directly during compute
CPU_REPACK | Same data rearranged for faster SIMD/vector access


<p>The virtual reservation was 15.3 GB. The OS was already committing pages against that reservation when the container limit was reached.</p></body></html>

With --no-mmap, run did one giant malloc(14GB) and tried to read the entire file into RAM before inference — hitting the 16GB limit halfway through. With mmap, the OS manages weight pages lazily, only loading from disk what's actually needed for the current computation, and evicting pages under memory pressure. The model fits because not all 14 GB needs to be in RAM simultaneously.