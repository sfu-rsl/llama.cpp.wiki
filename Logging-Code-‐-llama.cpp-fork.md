<html><head></head><body><h1>llama.cpp Memory Management</h1>
<hr>
<h2>Weights</h2>
<p><code>llama-model-loader.cpp</code></p>
<pre><code class="language-c">buft = select_weight_buft(hparams, t_meta, op, buft_list);
</code></pre>
<p>The grouping key for weights is <code>buft_list</code> — each device (CPU, GPU0, GPU1…) has a <code>buft_list</code> entry. All weight tensors routed to the same device share one buffer. The routing logic is in <code>select_weight_buft()</code> at <code>llama-model-loader.cpp:1033</code>.</p>
<pre><code>--n-gpu-layers 0     → everything on CPU
--n-gpu-layers 20    → layers 0–19 on GPU, rest on CPU
--n-gpu-layers 9999  → all layers on GPU (9999 just means "more than exist")
</code></pre>
<p>The only limitation is VRAM capacity.</p>
<blockquote>
<p>Once <code>llama_load_model_from_file</code> returns, weight memory is fixed. It never changes — same size from load to free.</p>
</blockquote>
<hr>
<h2>Weights: mmap path</h2>
<p><code>llama-model.cpp</code></p>
<pre><code class="language-c">// Instead of copying, register the mmap pages with the GPU driver
// registering essentially tells it to not move or swap the pages.
LLAMA_LOG_INFO("%s: Weights: Following the mmap path, where the mmap pages are regostered with the GPU driver. \n", __func__);
LLAMA_LOG_INFO("%s: Weights: addr+first is skip header and CPU tensors, last - first is the GPU slice. \n", __func__);
ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + first, last - first, max_size);
</code></pre>
<p><code>mmap</code> + <code>buffer_from_host_ptr</code> means bytes live in CPU RAM; the GPU gets a pointer to them and accesses them slowly.</p>
<p>After loading, llama.cpp releases mmap pages it no longer needs — the file header, metadata, and pages for layers that went to GPU. Only pages for CPU layers are kept, freeing virtual address space.</p>
<p><code>llama-model-loader.cpp</code></p>
<pre><code class="language-c">
LLAMA_LOG_DEBUG("%s: offloading header + metadata + GPU tensor pages\n", __func__);
mapping-&gtunmap_fragment(0, mmap_used.first);
if (mmap_used.second != 0) {
   LLAMA_LOG_DEBUG("%s: offloading tail after last CPU tensor\n", __func__);
   mapping-&gtunmap_fragment(mmap_used.second, mapping->size());}
</code></pre>
<hr>
<h2>Weights: no-mmap path</h2>
<p><code>llama-model.cpp</code></p>
<pre><code class="language-c">// Allocate one big buffer for all tensors going to this backend
LLAMA_LOG_INFO("%s: Weights: Following the no-mmap path, where the one big buffer is allocated for all tensors going to this backend. \n", __func__);
buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer

// then load_all_data() reads from disk and memcpy's into buf
</code></pre>
<p><code>malloc</code> + <code>cudaMalloc</code> + <code>cudaMemcpy</code> means bytes live in VRAM; the GPU accesses them at full speed. You can only <code>cudaMalloc</code> as much as VRAM allows.</p>
<p>The CPU copy can be freed after load if nothing needs CPU access to those layers, but the code doesn't explicitly do this.</p>
<hr>
<h2>mmap vs no-mmap</h2>

  | mmap | no-mmap
-- | -- | --
Data path | disk → CPU RAM pages (OS managed, lazy) → GPU pointer | disk → CPU RAM buffer (explicit malloc) → VRAM (explicit cudaMemcpy)
GPU speed | Slow (pointer to CPU RAM) | Full speed
Memory overhead | Lower | Higher
Startup time | Faster | Slower


<hr>
<h2>Scratch Buffers</h2>
<blockquote>
<p>After <code>sched_reserve()</code> runs at context creation, scratch size is fixed for normal inference.</p>
</blockquote>
<p><code>llama-context.cpp</code></p>
<pre><code class="language-c">
LLAMA_LOG_INFO("%s: Scratch Buffers: Creates scheduler with no memory yet\n", __func__);
sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
</code></pre>
<ul>
<li><strong>Calls 1–3</strong> — feature detection only; scratch sizing is a side effect</li>
<li><strong>Calls 4–6</strong> — actual scratch sizing: PP → TG → PP again to stabilize</li>
</ul>
<p><strong>Call 4</strong> — worst-case prompt-preserving graph:</p>
<p><code>llama-context.cpp</code></p>
<pre><code class="language-c">
LLAMA_LOG_INFO("%s: Scratch Buffers: Building the worst case prompt-preserving graph\n", __func__);
auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get(),
    model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
</code></pre>
<p><strong>Call 5</strong> — worst-case token generation graph:</p>
<pre><code class="language-c">
LLAMA_LOG_INFO("%s: Scratch Buffers: Building worst case token generation graph\n", __func__);
auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
</code></pre>
<p><strong>Bump pointer reset:</strong></p>
<p><code>llama-context.cpp</code></p>
<pre><code class="language-c">
LLAMA_LOG_INFO("%s: Scratch Buffers: Rewinding pointers to start\n", __func__);
ggml_backend_sched_reset(sched.get());
</code></pre>
<hr>
<h2>Freeing Weights</h2>
<p><code>llama-model.cpp</code></p>
<pre><code class="language-c">

void llama_model_free(llama_model * model) {
    LLAMA_LOG_INFO("%s: Weights: Destructor chain activated\n", __func__);
    delete model;
}


</code></pre>
<p><strong>Destructor chain:</strong></p>
<pre><code>llama_free_model(model)
  → delete llama_model
    → ~impl() destructs
      → ctxs_bufs vector destructs
        → each ggml_backend_buffer_ptr destructs
          → ggml_backend_buffer_free()
            → cudaFree()     (GPU layers)
            → munmap()       (mmap CPU layers)
            → free()         (no-mmap CPU layers)
</code></pre></body></html>


Next Steps:
- run on docker with 12gb ram, disable gpu
- Terminal output with medium-sized (long session) and bigger-model (anything that breaks - priority) and get the log
- Maybe edit logs to be more information comprehensive
- When does it initialize or free?