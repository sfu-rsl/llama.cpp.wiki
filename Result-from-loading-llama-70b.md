# GGUF header read

`llama_model_loader: loaded meta data with 36 key-value pairs and 724 tensors`

# metadata dump

``- kv   0: general.architecture = llama`
`- kv   1: general.type = model`
`...`
`- kv  35: quantize.imatrix.chunks_count = 689`
`- type iq1_s: 238 tensors``

# tokenizer load

`init_tokenizer: initializing tokenizer for type 2
load: 0 unused tokens
load: control token: 128254...
load: control token: 128249...`

# model info print

`print_info: arch = llama
print_info: n_layer = 80
print_info: n_embd = 8192
...
print_info: model params = 70.55 B`

# tensor assignment

`load_tensors: layer   0 assigned to device CPU, is_swa = 0
load_tensors: layer   1 assigned to device CPU, is_swa = 0
...
load_tensors: layer  80 assigned to device CPU, is_swa = 0`

# tensor metadata registration

`create_tensor: loading tensor token_embd.weight
create_tensor: loading tensor output_norm.weight
...
create_tensor: loading tensor blk.79.ffn_up.weight`

# context construction

`llama_context: constructing llama_context
llama_context: n_ctx = 131072
llama_context: n_batch = 2048`

# KV cache

`llama_kv_cache: size = 40960.00 MiB (131072 cells, 80 layers)
K (f16): 20480.00 MiB, V (f16): 20480.00 MiB`

KV cache object created — but because this is the no_alloc=1 probe run, it allocates a dummy zero-size buffer. The 40960 MiB is just the reported size, not actual RAM.

# Scratch buffer reserve

`llama_kv_cache: size = 40960.00 MiB (131072 cells, 80 layers)
CPU compute buffer size = 466.50 MiB
[MEMCHECK @ pre-scratch-alloc] RSS=69.2 MB  Virt=157.2 MB
[MEMCHECK @ post-scratch-alloc] RSS=77.4 MB  Virt=279.7 MB`

One giant malloc for all the weights, OS says yes immediately, hands out virtual address space, but no physical RAM committed until load_all_data actually writes tensor bytes into those pages. That's why RSS only starts climbing during the tensor reads — that's when pages get touched for the first time and the OS has to back them with real RAM.

`0.00.290.573 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
0.00.290.579 I common_memory_breakdown_print: |   - Host               |                 55409 = 13983 +   40960 +     466                |
0.00.290.580 I common_memory_breakdown_print: |   - CPU_REPACK         |                  1128 =  1128 +       0 +       0                |`

`Host: 55409 = 13983 + 40960 + 466`

7937 MiB available, 55409 MiB needed — 48496 MiB short. So it tries shrinking the context to reduce that 40960 MiB KV cache number, which is the only thing it can control. It can't shrink the weights (13983) or the compute buffers (466). That's why reducing context to 4096 helps — KV cache drops from 40960 to 1280 — but the weights stay at 13983 and the total is still 15545 MiB, which still exceeds 7937 MiB available. So the fit check fails entirely.

# Second probe: GGUF header read -> Metadata dump -> Tokenizer load -> Model hparams printed -> Layer device assignment -> Tensor metadata registration -> done_getting_tensors -> Buffer sizes reported as zero 0 (no_alloc=1) -> llama_context constructed -> KV cache created -> Backend enumeration

`llama_kv_cache: size = 1280.00 MiB (4096 cells, 80 layers)
CPU compute buffer size = 282.50 MiB
[MEMCHECK @ pre-scratch-alloc] RSS=76.4 MB  Virt=164.1 MB
[MEMCHECK @ post-scratch-alloc] RSS=78.5 MB  Virt=275.7 MB`

`0.00.507.970 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
0.00.507.985 I common_memory_breakdown_print: |   - Host               |                 15545 = 13983 +    1280 +     282                |
0.00.507.986 I common_memory_breakdown_print: |   - CPU_REPACK         |                  1128 =  1128 +       0 +       0                |`

`Host: 15545 = 13983 + 1280 + 282`

`failed to fit params to free device memory: was unable to fit model into system memory by reducing context, abort`

but it doesn't abort the whole program. it just stops trying to fit and proceeds with the load anyway.

# Third actual load

`print_info: no_alloc = 0
load_tensors: loading model tensors (mmap = false, direct_io = false)`

## Buffer allocation

CPU buffer — tensors stored exactly as they are in the file. Used as-is during compute.
CPU_REPACK buffer — same data but rearranged in memory into a layout that's faster for the CPU's SIMD/vector instructions to process.

The reason only 2 out of 724 tensors end up in CPU_REPACK in the log is that CPU_REPACK only supports certain quantization types. Most of the tensors in this model are IQ1_S, IQ1_M, IQ2_XXS etc — the very aggressive quantizations that Unsloth used — and those types aren't supported by the repacking code.

`[MEMCHECK @ pre-buffer-alloc]  RSS=76.8 MB   Virt=164.1 MB
[MEMCHECK @ post-buffer-alloc] RSS=78.8 MB   Virt=14147.3 MB`

`[MEMCHECK @ pre-buffer-alloc]  RSS=78.8 MB   Virt=14147.3 MB
[MEMCHECK @ post-buffer-alloc] RSS=80.8 MB   Virt=15276.1 MB`

`CPU model buffer size    = 13983.20 MiB`
`CPU_REPACK model buffer size =  1128.88 MiB`

Total committed to virtual: ~15.1 GB. RSS still only ~80 MB.

## Load tensors - actual disk reads start

`[MEMCHECK @ pre-load-all-data] RSS=80.8 MB  Virt=15276.1 MB
load_tensors: loads all the data by reading from disk and memcpy's into buf`

`read-606MB:   RSS=588.8 MB    ← layer ~0-1
read-1062MB:  RSS=1096.8 MB   ← layer ~2
read-1545MB:  RSS=1580.8 MB   ← layer ~5
read-2053MB:  RSS=2120.8 MB   ← layer ~8
read-2587MB:  RSS=2622.8 MB   ← layer ~10
read-3077MB:  RSS=3112.8 MB   ← layer ~13
read-3600MB:  RSS=3662.8 MB   ← layer ~17
read-4135MB:  RSS=4169.9 MB   ← layer ~20
read-4626MB:  RSS=4660.8 MB   ← layer ~23
read-5160MB:  RSS=5195.1 MB   ← layer ~26
read-5651MB:  RSS=5686.8 MB   ← layer ~29
read-6185MB:  RSS=6220.2 MB   ← layer ~32
read-6676MB:  RSS=6712.8 MB   ← layer ~35
read-7181MB:  RSS=7246.8 MB   ← layer ~39
read-7689MB:  RSS=7741.8 MB   ← layer ~42`

`read-7689MB tensor=blk.42.attn_output.weight   RSS=7741.8 MB
[silence]`

The process just stops. That's the kernel OOM killer — it sees the container hit 16 GB, picks the biggest process, and kills it with SIGKILL. SIGKILL can't be caught, so no cleanup code runs, no final log lines appear.

* Weights read so far: ~7.7 GB
* KV cache: 1.28 GB
* Compute scratch: 282 MB
* OS/process overhead: ~200 MB
* Total: ~9.5 GB RSS

But the virtual reservation is 15.3 GB, and the OS was already starting to commit those pages. The container's 16 GB limit was hit.

With --no-mmap, run did one giant malloc(14GB) and tried to read the entire file into RAM before inference — hitting the 16GB limit halfway through. With mmap, the OS manages weight pages lazily, only loading from disk what's actually needed for the current computation, and evicting pages under memory pressure. The model fits because not all 14 GB needs to be in RAM simultaneously.