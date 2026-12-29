---
tags:
  - performance
  - optimization
  - developer-guide
render_macros: true
---

# Performance Tuning

Guidelines for optimizing `milk` pipeline throughput and latency, covering OS-level configuration,
process scheduling, memory layout, and GPU acceleration.

See also: [Process Info](../guide/procinfo.md) · [Streams](../guide/streams.md) · [FPS](../guide/fps.md) ·
[Debugging](debugging.md) · [FAQ](../quickstart/faq.md) ·
[Code-Level Optimization Rules](<{{ github_blob_url }}/.agents/rules/performance-practices.md>)
· [Code Assist Tools](../developer/code_assist.md)

______________________________________________________________________

## 1. Measuring Performance

### 1.1. Loop Frequency

Use `milk-procinfo-list` to monitor the Hz column for each compute unit. This is the most direct
measure of pipeline throughput.

### 1.2. Semaphore Latency

Benchmark the fundamental IPC latency:

```bash
$ milk-semloopspeed 10000
```

Typical values on modern hardware:

- **x86_64 (bare metal):** 200–500 kHz
- **ARM (embedded):** 50–150 kHz
- **VM / container:** 30–100 kHz (overhead from virtualization)

### 1.3. Stream Timing

Use `milk-streamCTRL` (milk-CTRL's streams view) to observe per-stream frame rates and detect bottlenecks
in the pipeline; its F6 CONNECTIONS view marks where a pipeline stalls.

______________________________________________________________________

## 2. CPU Pinning

Bind compute-critical processes to dedicated CPU cores to avoid context-switch overhead and cache
thrashing.

### 2.1. Using `taskset`

```bash
# Pin to core 4 (run in foreground or start background loop)
$ taskset -c 4 milk-fpsexec-mymodule -n myunit runstart

# Pin to cores 4-7
$ taskset -c 4-7 milk-fpsexec-mymodule -n myunit runstart
```

### 2.2. Kernel Isolation (`isolcpus`)

For maximum determinism, isolate cores from the Linux scheduler at boot time:

```bash
# Add to kernel command line (GRUB)
isolcpus=4,5,6,7
```

Then only explicitly pinned processes will run on those cores.

<!-- prettier-ignore -->

!!! important

    Isolated cores are invisible to normal scheduling. All system services, interrupts, and other
    processes will be confined to the remaining cores.

______________________________________________________________________

## 3. Real-Time Scheduling

### 3.1. `SCHED_FIFO`

For latency-critical loops, elevate the scheduling policy (or configure `procinfo->RT_priority`):

```bash
$ sudo chrt -f 49 milk-fpsexec-mymodule -n myunit run
```

Priority range: 1 (lowest) to 99 (highest). Avoid 99 which is reserved for kernel threads.

### 3.2. Permissions

A process needs permission to use real-time priorities, and to lock its streams in RAM. Any one of
these routes gives it:

- An `rtprio` limit for the user:

    ```bash
    # /etc/security/limits.d/milk.conf
    @realtime  -  rtprio  95
    @realtime  -  memlock unlimited
    ```

    Add users to the `realtime` group.

- A system-level systemd unit with `LimitRTPRIO=` and `LimitMEMLOCK=` (see
  [User and System Units](systemd.md#4-user-and-system-units)).

- A root-owned setuid `milk-makecsetandrt`, which applies a unit's `.procinfo.RTprio` and
  `.procinfo.cset` when it starts (see
  [Global install without sudo](../developer/tooling.md#62-global-install-without-sudo)).

`milk-setup-caps` does not grant real-time priority: it only grants the perf-counter capability to
`milk-CTRL`.

______________________________________________________________________

## 4. Shared Memory Configuration

### 4.1. tmpfs Size

By default, `/dev/shm` may be limited to 50% of RAM. For large stream buffers, increase it:

```bash
# Temporary
$ sudo mount -o remount,size=16G /dev/shm

# Permanent: add to /etc/fstab
tmpfs /dev/shm tmpfs defaults,size=16G 0 0
```

### 4.2. Huge Pages

For very large streams, huge pages reduce TLB misses:

```bash
# Allocate 1024 huge pages (2 MB each = 2 GB)
$ echo 1024 | sudo tee \
    /proc/sys/vm/nr_hugepages
```

To enable huge pages for `ImageStreamIO` shared memory streams ≥ 2 MB:

```bash
$ export MILK_SHM_HUGETLB=1
```

When set, `ImageStreamIO_createIm_gpu()` uses `MAP_HUGETLB` for its `mmap()` call. If huge pages are
unavailable, it falls back to normal pages automatically.

### 4.3. Freed Memory

milk-cli, milk-script and compute units keep the memory they free for reuse: blocks up to 32 MiB come
from the heap, which is not trimmed while less than 256 MiB of it is free. A buffer that a loop frees
and allocates again (a calculator temporary, a module's output image) then reuses the same pages
instead of faulting fresh ones in each time, which costs about 300 µs per 2 MiB. Without this, glibc
moves its thresholds as blocks are freed, and whether a loop pays that cost depended on what had been
allocated before. The process keeps up to 256 MiB that it no longer uses; blocks larger than 32 MiB
are still mapped and unmapped each time. To set other values, give glibc's own malloc tunables in
`GLIBC_TUNABLES` (for example `glibc.malloc.trim_threshold=67108864`): milk then leaves malloc alone.

______________________________________________________________________

## 5. GPU Acceleration (CUDA)

### 5.1. Build with CUDA

```bash
$ cmake .. -DUSE_CUDA=ON \
    -DCUDAToolkit_ROOT=/usr/local/cuda
$ make -j$(nproc)
```

### 5.2. GPU Memory Pinning

No milk module pins stream buffers with `cudaHostRegister()`, so GPU-enabled modules (e.g.,
`linalgebra` with cuBLAS) have no zero-copy access to shared memory: they copy stream data to and
from the GPU.

### 5.3. Multi-GPU

Set the GPU device before launching:

```bash
$ CUDA_VISIBLE_DEVICES=1 milk-fpsexec-gpumodule fpsinit
```

______________________________________________________________________

## 6. Network Tuning (for Valkey sync)

When using `milk-fps-valkey` across hosts, minimize network latency:

```bash
# Disable Nagle's algorithm
$ sysctl -w net.ipv4.tcp_nodelay=1

# Increase socket buffer sizes
$ sysctl -w net.core.rmem_max=16777216
$ sysctl -w net.core.wmem_max=16777216
```

See also: [Valkey Integration](../guide/valkey.md)

______________________________________________________________________

## 7. Quick Checklist

| Item                   | Command / Config                     |
| ---------------------- | ------------------------------------ |
| Check loop Hz          | `milk-procinfo-list`                 |
| Semaphore benchmark    | `milk-semloopspeed 10000`            |
| Pin to core 4          | `taskset -c 4 <cmd>`                 |
| RT priority 49         | `sudo chrt -f 49 <cmd>`              |
| Increase `/dev/shm`    | `mount -o remount,size=16G /dev/shm` |
| Huge pages for streams | `export MILK_SHM_HUGETLB=1`          |
| Enable CUDA            | `cmake .. -DUSE_CUDA=ON`             |
| Vec missed report      | `cmake .. -DVEC_REPORT=ON`           |
| PGO build              | `cmake .. -DUSE_PGO=GENERATE`        |
| Static LTO build       | `cmake .. -DUSE_STATIC_LTO=ON`       |
| PGO + Static LTO       | `-DUSE_PGO=USE -DUSE_STATIC_LTO=ON`  |
| Valkey low-latency     | `sysctl -w net.ipv4.tcp_nodelay=1`   |

______________________________________________________________________

← [Documentation Index](../index.md)
