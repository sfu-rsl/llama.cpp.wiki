Inference Setup

<img width="1440" height="1120" alt="image" src="https://github.com/user-attachments/assets/a279923b-9e0c-4722-bc56-1db78991840e" />

Overview of Memory Laod
<img width="1440" height="1070" alt="image" src="https://github.com/user-attachments/assets/e5e8ffa2-de8d-4228-99eb-5948538edc41" />

Weights
<img width="1440" height="1234" alt="image" src="https://github.com/user-attachments/assets/ac19d945-5f98-4359-8d2e-0a0a101459e6" />


| Property | mmap | no-mmap |
|----------|------|---------|
| Allocated by | OS via `mmap()` | `ggml_backend_alloc_ctx_tensors_from_buft()` → `malloc()` |
| When allocated | Model load — `init_mappings()` | Model load — `load_all_data()` |
| RAM at startup | Zero — virtual address only | Full model size immediately |
| Physical RAM | Faulted in page by page on first access | Fully committed upfront |
| GPU copy | `ggml_backend_dev_buffer_from_host_ptr()` — wraps mmap region | `cudaMalloc()` + explicit `memcpy` |
| During inference | Read-only — never written or moved | Read-only — never written or moved |
| OS can evict | Yes — pages reclaimed under memory pressure | No — heap allocation stays resident |
| Freed by | `munmap()` via `~llama_mmap()` | `free()` via `ggml_backend_buffer_free()` |
| GPU freed by | `cudaFree()` via `ggml_backend_buffer_free()` | `cudaFree()` via `ggml_backend_buffer_free()` |
| When freed | `llama_free_model()` | `llama_free_model()` |
| Owned by | `llama_model` | `llama_model` |
| Can grow | No | No |

Temporary Scratch Buffers
<img width="1440" height="760" alt="image" src="https://github.com/user-attachments/assets/58d58f3a-7fad-4e29-af9d-5c415c7eee24" />

| Property | Detail |
|----------|--------|
| Allocated by | `ggml_backend_sched_new()` + `ggml_gallocr_reserve_n()` → `malloc()` / `cudaMalloc()` |
| When allocated | Context creation — `sched_reserve()` |
| How sized | Dry-run PP + TG + PP graphs, measure peak simultaneously-live tensor bytes |
| What lives in it | Q, K, V tensors — attention scores — FFN activations — layer norm temps |
| Allocation mechanism | Bump allocator — ptr + N to allocate, not `malloc()` |
| Per-token cost | Zero `malloc`/`free` calls — pointer advance only |
| "Free" per pass | `ggml_backend_sched_reset()` — resets bump pointer to start |
| Data after reset | Stale bytes still physically in buffer — overwritten next pass |
| Can grow | Only if `sched_reserve()` re-runs (LoRA change, causal attn change etc.) |
| Location | CPU heap (CPU backend) or GPU VRAM (GPU backend) |
| Freed by | `ggml_backend_sched_free()` → `free()` or `cudaFree()` |
| When freed | `llama_free(ctx)` |
| Owned by | `llama_context` via `sched` unique_ptr |