

# KV-Cache Lifecycle Logging Guide

Instrumentation for llama.cpp that records when the KV-cache is allocated, filled during inference, and cleared during eviction.

---

## What Gets Logged

| Phase | Event | When |
|-------|-------|------|
| INIT | `cache_created` | Constructor — all buffers allocated and zeroed |
| FILL | `batch_applied` | Each `llama_decode` call — one record per micro-batch |
| FILL | `slot_filled` | Each token written to a cell (verbose only) |
| CLEAR | `cache_cleared` | Full cache reset via `clear()` |
| CLEAR | `seq_rm` | Sequence-range eviction |
| CLEAR | `seq_keep` | Evict all except one sequence |
| CLEAR | `defrag` | Cell relocation during defragmentation |

---

## Files

| File | Purpose |
|------|---------|
| `src/kv_cache_logger.h` | Header with all logging macros |
| `src/llama-kv-cache.cpp` | Patched with macro call sites |
| `analyze_kv_log.py` | Post-run analysis script |

---

## Setup

### 1. Place the header

Copy `kv_cache_logger.h` into `src/` alongside the other source files. No separate `.cpp` file or CMake change is needed — the header is self-contained.

### 2. Build

```bash
cmake -B build
cmake --build build --config Release -j$(nproc)
```

With GPU offload:

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)
```

---

## Capturing Logs

Run your model with `-v` (required — without it `LLAMA_LOG_INFO` is suppressed and the log will be empty):

```bash
./build/bin/llama-cli -m your-model.gguf -p "your prompt" -v 2>&1 \
    | grep '"phase"' | grep -oP '\{.*\}' > kv_lifecycle.jsonl
```

---

## Analysis

```bash
# Summary
python3 analyze_kv_log.py kv_lifecycle.jsonl

# Detailed per-event tables
python3 analyze_kv_log.py kv_lifecycle.jsonl --verbose
```

---

## Output Format

Every record is a JSON-Lines object. `ts_us` is microseconds since process start.

```json
{"ts_us":87641086628,"phase":"INIT","event":"cache_created","kv_size":131072,"n_layer":34,"n_stream":1,"type_k":"f16","type_v":"f16","offload":true}
{"ts_us":87652827489,"phase":"FILL","event":"batch_applied","n_tokens":243,"n_stream":1,"head_before":7}
{"ts_us":87660100000,"phase":"CLEAR","event":"seq_rm","seq_id":0,"p0":0,"p1":238,"cells_freed":238}
```
