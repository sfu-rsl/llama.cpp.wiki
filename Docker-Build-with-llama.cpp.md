## Dockerfile

```dockerfile
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y \
    bash curl htop stress-ng \
    build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /experiment
CMD ["/bin/bash"]
```

## docker-compose.yml

```yaml
services:
  pixel-pro-sim:
    build: .
    image: pixel-pro-sim
    container_name: pixel-pro-sim
    mem_limit: 16g
    memswap_limit: 16g
    cpus: 6
    stdin_open: true
    tty: true
    volumes:
      - ../llama.cpp:/experiment/llama.cpp
```

## Build & Run

```bash

cd pixel-pro-sim
docker compose build
docker compose run pixel-pro-sim bash
cd /experiment/llama.cpp
# compile optimized (-O2) but keep debug symbols and keep #ifndef NDEBUG blocks active
cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGGML_CUDA=OFF
# skip CUDA backend — no GPU in this container
cmake --build build -j6
```

