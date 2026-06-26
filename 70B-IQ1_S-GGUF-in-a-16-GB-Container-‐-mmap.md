# Loading a 70B IQ1_S GGUF with mmap — How It Survives 16 GB

A walkthrough of the same model loaded with `mmap=true`. Compared to the no-mmap run which OOM-killed at `blk.42.attn_output.weight` (RSS 7741 MB), the mmap run completes the load, creates a context, and serves inference — all within the same 16 GB container.

---

## Summary of the three passes

| Pass | Purpose | `no_alloc` | `n_ctx` | KV cache | Model (virtual) | Compute | **Host total** | How it ended |
|------|---------|:---------:|:-------:|---------:|----------------:|--------:|---------------:|--------------|
| **1 — First probe** | Fit check | `1` | 131072 | 40960 | 13983 | 466 | **55409 MiB** | Fails — 48496 MiB short → shrink context |
| **2 — Second probe** | Fit check, reduced ctx | `1` | 4096 | 1280 | 13983 | 282 | **15545 MiB** | Fails — still over → gives up, proceeds anyway |
| **3 — Actual load** | Real tensor read | `0` | 4096 | 1280 | 13983 (virtual) | 282 | **~2 MB RSS increase** | ✅ Succeeds — inference begins |

Passes 1 and 2 are identical to the no-mmap run. The critical divergence happens in Pass 3.

---

## Passes 1 and 2 — Same as no-mmap

Both probe passes use `no_alloc=1` — no weight bytes are ever loaded, just tensor metadata structs. The memory breakdown math is identical:

```
Pass 1:  55409 MiB needed  (weights=13983 + KV=40960 + compute=466)
Pass 2:  15545 MiB needed  (weights=13983 + KV=1280  + compute=282)
Available: 7937 MiB → both fail
```

The fit-check gives up and proceeds to load anyway. Same result as no-mmap up to this point.

---
## Pass 3 — Actual load (`no_alloc=0`, `mmap=true`)

This is where the two paths diverge completely. Three things happen in this order:

---

### Step 1 — CPU_REPACK: the one exception to lazy loading

Not all tensors can go through mmap. The 81 `attn_v` weights and `output.weight` need to be
repacked into a SIMD-friendly `q5_K_8x8` layout for faster CPU matmul. Because repacking
modifies the bytes, read-only mmap pages won't work — so these tensors use the no-mmap path
**first**, before the mmap call even happens:

```
load_tensors: Following the no-mmap path    → 1128.88 MiB  (physical RAM, explicitly read)

repack: blk.0.attn_v.weight  with q5_K_8x8
repack: blk.1.attn_v.weight  with q5_K_8x8
... (80 layers)
repack: blk.79.attn_v.weight with q5_K_8x8
```

After this step:
```
RSS: ~80 MB → ~7511 MB    ← +1128 MB weights read from disk
                             + ~6300 MB OS/process/probe run baseline
```

---

### Step 2 — mmap: virtual addresses assigned, zero additional physical RAM

Now the remaining 14423 MiB of weights are mmap'd:

```
load_tensors: Following the mmap path       → 14423.20 MiB (virtual only)

[MEMCHECK @ pre-buffer-alloc]  RSS=7511 MB   Virt=15283 MB
[MEMCHECK @ post-buffer-alloc] RSS=7513 MB   Virt=16411 MB
```

```
RSS delta:   7511 → 7513 MB  =  +2 MB    ← only ggml_backend_buffer control structs
Virt delta: 15283 → 16411 MB = +1128 MB  ← 14423 MiB of weight addresses assigned
                                             (no pages read, no physical RAM committed)
```

The mmap call itself only costs 2 MB of physical RAM. The 7511 MB was already there from
Step 1 — not caused by mmap.

Compare to no-mmap, where the equivalent step malloc'd all 14 GB upfront and then read the
entire file from disk, climbing to 7741 MB RSS before the OOM kill at layer 42.

---

### Step 3 — Partial unmap: release unneeded regions

After all tensors are registered, llama.cpp releases virtual address ranges it no longer needs:

```
load_all_data: offloading header + metadata + GPU tensor pages
load_all_data: offloading tail after last CPU tensor
```

Two `munmap()` calls release:
- The GGUF file header and metadata region at the start of the file
- Any bytes beyond the last tensor at the end of the file

The weight pages in between remain mapped — still virtual-only. The OS will fault them into
physical RAM during inference as each layer is computed.

---

### Memory state after load completes

```
Component                   Physical RAM    Virtual
─────────────────────────────────────────────────────
Weights (CPU_REPACK)         1128 MiB       1128 MiB   read from disk in Step 1
Weights (mmap)                  0 MiB      14423 MiB   addresses only, no pages yet
Process/OS baseline           ~200 MiB       ~200 MiB
─────────────────────────────────────────────────────
After load only              ~1328 MiB     ~15751 MiB

Then context is created:
  KV cache                    1280 MiB       1280 MiB   malloc'd, zeroed
  Output buffer               0.49 MiB       0.49 MiB   malloc'd
  Scratch buffers              282 MiB        282 MiB   malloc'd
─────────────────────────────────────────────────────
Final physical RSS           ~2891 MiB     ~17389 MiB
```

The no-mmap run hit 7741 MB RSS and was still climbing when the OOM killer fired.
The mmap run commits only ~2.9 GB physical RAM for the same model and context — well under 16 GB.



## Context creation — what gets allocated and where

Context creation follows the same sequence regardless of mmap. All of these are physical RAM:

### Output buffer — `output_reserve()`

```
CPU output buffer size = 0.49 MiB
```

```
size = n_seq_max × n_vocab × 4 bytes
     = 1 × 128256 × 4
     = 0.49 MiB
```

One contiguous `malloc`. Holds logit scores (one float per vocabulary token) after each forward pass. Overwritten every token. Can grow if a batch requests more outputs than `n_outputs_max`.

### KV cache — `create_memory()`

```
CPU KV buffer size = 1280.00 MiB (4096 cells, 80 layers)
K (f16): 640.00 MiB,  V (f16): 640.00 MiB
```

```
size = 2 × n_layers × n_embd_k_gqa × n_ctx × sizeof(f16)
     = 2 × 80 × 1024 × 4096 × 2
     = 1280 MiB
```

One contiguous `malloc`, zeroed immediately. **Fixed for the lifetime of the context — never resized, never freed until `llama_free(ctx)`.**  
Each of the 4096 slots stores a K vector and a V vector for every layer. Slots fill up token by token during inference. The `v_cells` metadata array (separate small allocation) tracks which slots are occupied and by which sequence.

### Scratch buffers — `sched_reserve()`

```
sched_reserve: Creating scheduler with no memory yet
sched_reserve: Building worst case prompt-preserving graph  (n_tokens=512)
sched_reserve: Building worst case token generation graph   (n_tokens=1)
sched_reserve: Running PP graph to stabilize
CPU compute buffer size = 282.50 MiB
graph nodes = 2487,  splits = 1
reserve took 7.06 ms
```

`sched_reserve()` runs three fake forward passes — no math, no real data:

```
PP dry run  (512 tokens)  → measures peak simultaneous intermediate tensors
TG dry run  (1 token)     → same for decode shape
PP dry run  (512 tokens)  → stabilizes final size
→ malloc 282.5 MiB  (worst case across all three)
```

This is the bump allocator arena. Every forward pass places Q, K, V, attention scores, FFN activations here sequentially, then resets the pointer at the end. Zero malloc/free calls during inference.

---

## Inference — how mmap pages actually get loaded

This is the key difference from no-mmap. Weight bytes are not in RAM yet when inference starts. They arrive on demand.

### Warmup pass

```
common_init_from_params: warming up the model with an empty run
FILL event: batch_applied n_tokens=2, slot_filled cell=0,1
process_ubatch: Scratch Buffers: Rewinding pointers to start
CLEAR event: cache_cleared data_zeroed=true
```

2 tokens processed through all 80 layers. Every weight matrix page that gets read for the first time causes a **page fault** — the CPU traps to the OS, which reads the 4 KB page from disk into a free RAM frame, then retries the instruction. After the warmup, the most-accessed weight pages are resident in RAM. KV slots 0 and 1 get filled, then cleared. Scratch buffer resets.

### Real request — prompt processing (PP phase)

```
update_slots: new prompt, n_tokens=36
FILL event: batch_applied n_tokens=36
FILL event: slot_filled stream=0 cell=0..35 pos=0..35
process_ubatch: Scratch Buffers: Rewinding pointers to start

prompt eval time = 31646 ms / 36 tokens (879 ms/token, 1.14 tok/s)
```

**What happened token by token (actually all 36 at once as a batch):**

```
1. Token embeddings looked up from tok_embd.weight (mmap page fault if not cached)
2. For each of 80 layers:
   a. attn_norm weights read from mmap
   b. Q,K,V projections computed → intermediate tensors placed in scratch buffer
   c. Attention: Q queries all 36 K vectors already in KV cache
   d. New K+V written into KV cache slots (v_cells updated via seq_add)
   e. FFN: gate/up/down weights read from mmap
   f. FFN intermediates placed in scratch buffer
3. Output projection → logits written to output buffer (0.49 MiB)
4. Scratch buffer pointer reset to start (282 MB "freed" instantly)
5. Sampler reads output buffer → picks next token
```

The 879 ms/token is so slow because:
- CPU-only inference on a 70B model
- First run — most weight pages faulting in from disk for the first time on each layer

### What survives after the prompt pass

```
KV cache slots 0-35:  filled with K+V vectors for all 36 prompt tokens  ← PERSISTS
Scratch buffer:       reset, all intermediate tensors gone               ← GONE
Output buffer:        overwritten next pass                              ← GONE
Weight pages:         resident in OS page cache (warm for next request)  ← OS decides
```

The KV cache is the only thing that actually accumulates. Everything else is ephemeral.

### Why 31 seconds for 36 tokens

The timing breaks down roughly as:

```
80 layers × (
   read attn weights from mmap   — page fault if cold: ~1-5 ms/page
 + matmul on CPU (IQ1_S dequant) — slow quantized multiply
 + read FFN weights from mmap    — page fault if cold
 + FFN matmul
)
+ 36 tokens processed in parallel (PP batch)
= ~31 seconds
```

Subsequent requests will be faster because the OS page cache keeps recently-used weight pages in RAM. The second request against the same weights will not page fault — pages are already resident.

---

## Why mmap works where no-mmap OOM'd

```
no-mmap:  malloc(14 GB) upfront → read entire file into RAM
          → RSS hits 7.7 GB at layer 42 → container ceiling → SIGKILL

mmap:     mmap(14 GB) → virtual addresses only → 0 physical RAM
          → OS loads 4 KB pages on demand during inference
          → only the pages needed RIGHT NOW are in RAM
          → OS evicts cold pages when pressure builds
          → model runs within available RAM indefinitely
```

The tradeoff: **mmap is slower on first access** (disk reads scattered throughout inference rather than one upfront bulk read) but **uses a fraction of the physical RAM**. For a model that doesn't fit in RAM at all, mmap is the only option.

---

## Key numbers side by side

| | no-mmap | mmap |
|---|---|---|
| RSS after load | 7741 MB (then OOM) | ~2891 MB |
| Physical RAM for weights | 7741 MB committed (then OOM) | 1128 MB (REPACK only) |
| Weight pages in RAM | all loaded upfront | only pages touched during inference |
| First-token latency | would be faster (all in RAM) | slower (page faults) |
| Fits in 16 GB container | ❌ OOM at layer 42 | ✅ |
| OS can evict weight pages | ❌ heap allocation | ✅ read-only mmap pages |
| Weight bytes modified | ✅ (for REPACK) | ❌ read-only, except REPACK subset |
