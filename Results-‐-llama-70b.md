<html><head></head><body><h1>LLaMA 70B — Load &amp; OOM Analysis</h1>
<blockquote>
<p><strong>Model:</strong> 70.55B params · 80 layers · n_embd 8192 · IQ1_S/IQ1_M quantization · 16 GB container limit</p>
</blockquote>
<hr>
<h2>Phases 01–06 — Startup</h2>
<pre><code>llama_model_loader: loaded meta data with 36 key-value pairs and 724 tensors

- kv   0: general.architecture = llama
- kv   1: general.type = model
- ...
- kv  35: quantize.imatrix.chunks_count = 689
- type iq1_s: 238 tensors

init_tokenizer: initializing tokenizer for type 2
load: 0 unused tokens
load: control token: 128254...
load: control token: 128249...

print_info: arch = llama
print_info: n_layer = 80
print_info: n_embd = 8192
...
print_info: model params = 70.55 B

load_tensors: layer   0 assigned to device CPU, is_swa = 0
load_tensors: layer   1 assigned to device CPU, is_swa = 0
...
load_tensors: layer  80 assigned to device CPU, is_swa = 0

create_tensor: loading tensor token_embd.weight
create_tensor: loading tensor output_norm.weight
...
create_tensor: loading tensor blk.79.ffn_up.weight
</code></pre>
<hr>
<h2>Phase 07–08 — Memory Probe 1: Full Context <code>no_alloc=1</code></h2>
<pre><code>llama_context: constructing llama_context
llama_context: n_ctx = 131072
llama_context: n_batch = 2048

llama_kv_cache: size = 40960.00 MiB (131072 cells, 80 layers)
K (f16): 20480.00 MiB, V (f16): 20480.00 MiB

CPU compute buffer size = 466.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=69.2 MB   Virt=157.2 MB
[MEMCHECK @ post-scratch-alloc] RSS=77.4 MB   Virt=279.7 MB
</code></pre>
<blockquote>
<p><strong>Note:</strong> Because this is a <code>no_alloc=1</code> probe run, it allocates a dummy zero-size buffer. The 40960 MiB is just the reported size, not actual RAM. One giant <code>malloc</code> hands out virtual address space, but no physical RAM is committed until <code>load_all_data</code> actually writes tensor bytes into those pages. That's why RSS only starts climbing during the tensor reads — that's when pages get touched for the first time and the OS has to back them with real RAM.</p>
</blockquote>
<pre><code>| memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
|   - Host               |                 55409 = 13983 +   40960 +     466                |
|   - CPU_REPACK         |                  1128 =  1128 +       0 +       0                |
</code></pre>
<p><code>Host: 55409 = 13983 + 40960 + 466</code></p>
<p><strong>❌ Fit check failed</strong></p>

  | MiB
-- | --
Available | 7,937
Needed | 55,409
Shortfall | 48,496


<p>But the virtual reservation is 15.3 GB, and the OS was already starting to commit those pages. The container's 16 GB limit was hit.</p></body></html>