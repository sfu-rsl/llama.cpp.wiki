<h2>Inference Setup</h2>
<img alt="Inference Setup" src="https://github.com/user-attachments/assets/a279923b-9e0c-4722-bc56-1db78991840e" style="max-width:100%;height:auto;" />

<h2>Overview of Memory Load</h2>
<img alt="Overview of Memory Load" src="https://github.com/user-attachments/assets/e5e8ffa2-de8d-4228-99eb-5948538edc41" style="max-width:100%;height:auto;" />

<h2>Weights</h2>
<img alt="Weights" src="https://github.com/user-attachments/assets/ac19d945-5f98-4359-8d2e-0a0a101459e6" style="max-width:100%;height:auto;" />

<table>
  <thead>
    <tr>
      <th>Property</th>
      <th>mmap</th>
      <th>no-mmap</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Allocated by</td><td>OS via <code>mmap()</code></td><td><code>ggml_backend_alloc_ctx_tensors_from_buft()</code> → <code>malloc()</code></td></tr>
    <tr><td>When allocated</td><td>Model load — <code>init_mappings()</code></td><td>Model load — <code>load_all_data()</code></td></tr>
    <tr><td>RAM at startup</td><td>Zero — virtual address only</td><td>Full model size immediately</td></tr>
    <tr><td>Physical RAM</td><td>Faulted in page by page on first access</td><td>Fully committed upfront</td></tr>
    <tr><td>GPU copy</td><td><code>ggml_backend_dev_buffer_from_host_ptr()</code> — wraps mmap region</td><td><code>cudaMalloc()</code> + explicit <code>memcpy</code></td></tr>
    <tr><td>During inference</td><td>Read-only — never written or moved</td><td>Read-only — never written or moved</td></tr>
    <tr><td>OS can evict</td><td>Yes — pages reclaimed under memory pressure</td><td>No — heap allocation stays resident</td></tr>
    <tr><td>Freed by</td><td><code>munmap()</code> via <code>~llama_mmap()</code></td><td><code>free()</code> via <code>ggml_backend_buffer_free()</code></td></tr>
    <tr><td>GPU freed by</td><td><code>cudaFree()</code> via <code>ggml_backend_buffer_free()</code></td><td><code>cudaFree()</code> via <code>ggml_backend_buffer_free()</code></td></tr>
    <tr><td>When freed</td><td><code>llama_free_model()</code></td><td><code>llama_free_model()</code></td></tr>
    <tr><td>Owned by</td><td><code>llama_model</code></td><td><code>llama_model</code></td></tr>
    <tr><td>Can grow</td><td>No</td><td>No</td></tr>
  </tbody>
</table>

<h2>Temporary Scratch Buffers</h2>
<img alt="Temporary Scratch Buffers" src="https://github.com/user-attachments/assets/58d58f3a-7fad-4e29-af9d-5c415c7eee24" style="max-width:100%;height:auto;" />

<table>
  <thead>
    <tr>
      <th>Property</th>
      <th>Detail</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Allocated by</td><td><code>ggml_backend_sched_new()</code> + <code>ggml_gallocr_reserve_n()</code> → <code>malloc()</code> / <code>cudaMalloc()</code></td></tr>
    <tr><td>When allocated</td><td>Context creation — <code>sched_reserve()</code></td></tr>
    <tr><td>How sized</td><td>Dry-run PP + TG + PP graphs, measure peak simultaneously-live tensor bytes</td></tr>
    <tr><td>What lives in it</td><td>Q, K, V tensors — attention scores — FFN activations — layer norm temps</td></tr>
    <tr><td>Allocation mechanism</td><td>Bump allocator — ptr + N to allocate, not <code>malloc()</code></td></tr>
    <tr><td>Per-token cost</td><td>Zero <code>malloc</code>/<code>free</code> calls — pointer advance only</td></tr>
    <tr><td>"Free" per pass</td><td><code>ggml_backend_sched_reset()</code> — resets bump pointer to start</td></tr>
    <tr><td>Data after reset</td><td>Stale bytes still physically in buffer — overwritten next pass</td></tr>
    <tr><td>Can grow</td><td>Only if <code>sched_reserve()</code> re-runs (LoRA change, causal attn change etc.)</td></tr>
    <tr><td>Location</td><td>CPU heap (CPU backend) or GPU VRAM (GPU backend)</td></tr>
    <tr><td>Freed by</td><td><code>ggml_backend_sched_free()</code> → <code>free()</code> or <code>cudaFree()</code></td></tr>
    <tr><td>When freed</td><td><code>llama_free(ctx)</code></td></tr>
    <tr><td>Owned by</td><td><code>llama_context</code> via <code>sched</code> unique_ptr</td></tr>
  </tbody>
</table>