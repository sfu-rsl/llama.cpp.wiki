**Weights**

`buft = select_weight_buft(hparams, t_meta, op, buft_list);`

For weights, the grouping key is buft_list — each device (CPU, GPU0, GPU1…) has a buft_list entry. All weight tensors routed to the same device share one buffer. The routing logic is in select_weight_buft() at llama-model-loader.cpp:1033.

`--n-gpu-layers 0     → everything on CPU
--n-gpu-layers 20    → layers 0-19 on GPU, rest on CPU
--n-gpu-layers 9999  → all layers on GPU (9999 just means "more than exist")
`
The only limitation is the capacity of VRAM

_The moment llama_load_model_from_file returns, the weight memory is fixed. It never changes. Same size from load to free._

**Weights, mmap path**

`// Instead of copying, register the mmap pages with the GPU driver
ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(
    dev, (char*)addr + first, last - first, max_size);`

mmap + buffer_from_host_ptr  implies bytes in CPU RAM, GPU can access but slowly because the GPU only gets a pointer to them

After loading is done, llama.cpp gives back to the OS any mmap pages it no longer needs — the file header, the metadata, and the pages for layers that went to GPU. It keeps only the pages for layers that stayed on CPU. This frees up virtual address space.

`                LLAMA_LOG_DEBUG("%s: offloading header + metadata + GPU tensor pages\n", func)
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    
                    LLAMA_LOG_DEBUG("%s: offloading tail after last CPU tensor\n", func)
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
`

**Weights, no mmap path**

`// Allocate one big buffer for all tensors going to this backend
buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
// then load_all_data() reads from disk and memcpy's into buf`

Malloc + cudaMalloc + cudaMemcpy implies bytes in VRAM, GPU accesses at full speed
_you can only cudaMalloc as much as VRAM allows_

The CPU copy can be freed after load if nothing needs CPU access to those layers, but the code doesn't explicitly do this.
-------------
- mmap trades speed for lower memory overhead and faster startup. 
- No-mmap trades memory and startup time for full GPU speed.
no-mmap:  disk → CPU RAM buffer (explicit malloc) → VRAM (explicit cudaMemcpy)
mmap:     disk → CPU RAM pages (OS managed, lazy) → GPU just gets a pointer to them
-------------


**Scratch Buffers**

_After sched_reserve() runs at context creation, the scratch size is fixed for normal inference_

`    LLAMA_LOG_INFO("%s: Scratch Buffers: Creates scheduler with no memory yet", __func__);
    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
`

calls 1-3  → feature detection only, scratch sizing is a side effect
calls 4-6  → the actual scratch sizing: PP → TG → PP again to stabilize

Call 4:
`        LLAMA_LOG_INFO("%s: Scratch Buffers: Building the worst case prompt-preserving graph", __func__);
        auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
`

Call 5:

`        LLAMA_LOG_INFO("%s: Scratch Buffers: Building worst case token generation graph", __func__);
        _reserve(n_seqs, n_seqs, n_se
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
`

Bump ptr reset

`        LLAMA_LOG_INFO("%s: Scratch Buffers: Rewinding pointers to start", __func__);
        ggml_backend_sched_reset(sched.get());
`


Free:

`
void llama_model_free(llama_model * model) {
    LLAMA_LOG_INFO("%s: Weights: Destructor chain activated", __func__);
    delete model;
}
`

`llama_free_model(model)
  → delete llama_model
    → ~impl() destructs
      → ctxs_bufs vector destructs
        → each ggml_backend_buffer_ptr destructs
          → ggml_backend_buffer_free()
            → cudaFree()     (GPU layers)
            → munmap()       (mmap CPU layers)
            → free()         (no-mmap CPU layers)`
------ 


