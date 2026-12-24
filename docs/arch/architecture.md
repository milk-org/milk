---
tags:
  - architecture
  - core-concepts
---

# Software Architecture

This document presents a hierarchical overview of the `milk` system architecture. It is the
recommended starting point for programmers who want to understand how the pieces fit together before
diving into code.

See also: [Programmer's Guide](programmers_guide.md) · [Dependency Graph](dependency_graph.md)

______________________________________________________________________

## 1. Purpose

`milk` is a **real-time image-processing framework** built for Adaptive Optics (AO) and
high-performance scientific computing. It orchestrates many small, independent compute units that
communicate through zero-copy shared memory, enabling microsecond-latency data pipelines.

______________________________________________________________________

## 2. Design Philosophy

| Principle                       | How it manifests                                                                                                       |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **Shared-memory microservices** | Each compute unit is a standalone process; data is exchanged via `/dev/shm/` with no serialization overhead.           |
| **Fault isolation**             | Every unit runs detached, its output in a file — a crash never brings down the rest of the pipeline.                   |
| **Live reconfiguration**        | Parameters live in shared memory (FPS); any process, CLI, or TUI can change them while the pipeline runs.              |
| **Layered build**               | The build system is tiered (Engine → Core → Full) so embedded or headless deployments only compile the minimal subset. |

______________________________________________________________________

## 3. The Three Pillars

All runtime communication in `milk` flows through three shared-memory subsystems:

```mermaid
graph TD
    subgraph "$MILK_SHM_DIR  —  Shared Memory"
        STREAMS["ImageStreamIO<br/>*.im.shm<br/>─────────<br/>Zero-copy tensors<br/>(images, cubes)"]
        FPS["FPS<br/>*.fps.shm · *.fps.d/<br/>─────────<br/>Parameters, state,<br/>unit lifecycle"]
        PINFO["processinfo<br/>proc.*.shm<br/>─────────<br/>Heartbeat, loop Hz,<br/>error flags"]
    end

    CU1["Compute Unit A"] -- "read/write<br/>frames" --> STREAMS
    CU2["Compute Unit B"] -- "read/write<br/>frames" --> STREAMS
    CU1 -- "sync params" --> FPS
    CU2 -- "sync params" --> FPS
    CU1 -- "heartbeat" --> PINFO
    CU2 -- "heartbeat" --> PINFO

    CLI["milk-cli"] -- "commands" --> FPS
    TUI["milk-fpsCTRL<br/>(TUI dashboard)"] -- "monitor/edit" --> FPS
    TUI -- "status" --> PINFO
    SCTRL["milk-streamCTRL"] -- "inspect" --> STREAMS

    classDef shm fill:#1a5276,stroke:#123,color:#fff
    classDef cu fill:#1e8449,stroke:#145,color:#fff
    classDef ui fill:#b7950b,stroke:#a80,color:#000
    class STREAMS,FPS,PINFO shm
    class CU1,CU2 cu
    class CLI,TUI,SCTRL ui
```

| Pillar                               | Shared Memory Path      | Deep-Dive Doc                       |
| ------------------------------------ | ----------------------- | ----------------------------------- |
| **ImageStreamIO** (Streams)          | `*.im.shm`              | [streams.md](../guide/streams.md)   |
| **FPS** (Function Processing System) | `*.fps.shm`, `*.fps.d/` | [fps.md](../guide/fps.md)           |
| **processinfo**                      | `proc.*.shm`            | [procinfo.md](../guide/procinfo.md) |

______________________________________________________________________

## 4. Layered Architecture

The codebase is organized in strict dependency layers. Lower layers have no knowledge of higher
ones.

```text
┌────────────────────────────────────────────────────────┐
│                    User Interfaces                     │
│  milk-cli · milk-CTRL · milk-script · milk.bash        │
│  milk-termview · milk-fpsCTRL · milk-procCTRL          │
├────────────────────────────────────────────────────────┤
│             CLI & Scripting Framework (USE_CLI)        │
│  CLIcore · milkscript · milkbash                       │
├───────────────────────────┬────────────────────────────┤
│  Plugins (USE_PLUGINS)    │  Calc & JIT (USE_CALC)     │
│  milk-extra (fft, image*…)│  milkprop · milkcalc (JIT) │
│  cacao (AO loop control)  │  milk-fpsexec-milk-calc    │
├───────────────────────────┴────────────────────────────┤
│               Core Modules (USE_COREMODS)              │
│  COREMOD_arith · COREMOD_memory                        │
│  COREMOD_tools · COREMOD_iofits (USE_CFITSIO)          │
├────────────────────────────────────────────────────────┤
│                     Engine (Linux)                     │
│  ImageStreamIO · milkcommon · milkfps                  │
│  milkcomputeunit · milkprocessinfo · milkdata          │
│  milk-fps-* · milk-fpsCTRL · milk-procCTRL             │
└────────────────────────────────────────────────────────┘
         ▼  External: cfitsio, FFTW, OpenBLAS, CUDA (optional)
```

Each layer corresponds to a **build tier** that can be compiled independently:

| Tier            | CMake Flags                                                        | What is built                                                                                    |
| --------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| **Engine**      | `-DUSE_COREMODS=OFF -DUSE_CLI=OFF`                                 | ImageStreamIO, milkcommon, milkfps, milkcomputeunit, milkdata, milkprocessinfo, standalone tools |
| **Core − FITS** | `-DUSE_CLI=OFF -DUSE_PLUGINS=OFF -DUSE_CALC=OFF -DUSE_CFITSIO=OFF` | Engine + COREMOD arith, memory, tools                                                            |
| **Core**        | `-DUSE_CLI=OFF -DUSE_PLUGINS=OFF -DUSE_CALC=OFF`                   | Core − FITS + `COREMOD_iofits`                                                                   |
| **Plugins**     | `-DUSE_CLI=OFF -DUSE_CALC=OFF`                                     | Core + `milk-extra` and `cacao` plugins + plugin `fpsexec` binaries                              |
| **Calc & JIT**  | `-DUSE_CLI=OFF -DUSE_PLUGINS=OFF`                                  | Core + `milkprop` + `milkcalc` (JIT + `milk-fpsexec-milk-calc`)                                  |
| **Standalone**  | `-DUSE_CLI=OFF`                                                    | Core + Plugins + Calc & JIT (all standalone `fpsexec` binaries, no CLI)                          |
| **Full**        | _(defaults)_                                                       | Everything: Standalone + `milk-cli`, `milk-script`, `milk.bash`, `milk-CTRL`, `milk-termview`    |

→ Details: [Build Tiers](../quickstart/build_tiers.md) · [Dependency Graph](dependency_graph.md)

______________________________________________________________________

## 5. Source Tree

```text
milk/
├── src/
│   ├── engine/                        ← Engine tier
│   │   ├── ImageStreamIO/             Zero-copy shared memory streams
│   │   ├── libmilkcommon/             Common OS/debug/SIMD utilities
│   │   ├── libfps/                    FPS core (parameter management)
│   │   ├── libcomputeunit/            FPS runtime: standalone main, units, conf/run
│   │   ├── libprocessinfo/            Heartbeat + process tracking
│   │   └── libmilkdata/               IMGID struct, image utilities
│   │
│   ├── tui/                           ← Engine-tier TUIs (fpsCTRL, procCTRL)
│   ├── prop/                          ← Shared-memory entity properties (milkprop)
│   ├── calc/                          ← Calculator, C-codegen JIT & milk.calc unit (milkcalc)
│   │
│   ├── cli/                           ← User-facing tools
│   │   ├── libmilkscript/             Scripting, sessions & bash co-process
│   │   ├── CLIcore/                   Interactive shell framework & milk-termview
│   │   └── overview/                  milk-CTRL dashboard (milk-streamCTRL opens it on F3)
│   │
│   ├── coremods/                      ← Core computation modules
│   │   ├── COREMOD_arith/             Arithmetic operations
│   │   ├── COREMOD_memory/            Memory management
│   │   ├── COREMOD_tools/             Utility functions
│   │   └── COREMOD_iofits/            FITS file I/O (requires cfitsio)
│   │
│   ├── milk_module_example/           ← Template / reference module
│   ├── perfbench/                     Performance benchmarks
│   ├── fpsvalkey/                     Valkey bridge (optional)
│   └── isio-tools/                    Low-level stream utilities
│
├── plugins/
│   ├── milk-extra-src/                ← General-purpose plugins
│   │   ├── fft/                      FFT transforms (FFTW)
│   │   ├── linalgebra/               Linear algebra (OpenBLAS/CUDA)
│   │   ├── linopt_imtools/           Linear optimization
│   │   ├── statistic/                Statistical analysis
│   │   ├── image_gen/                Image generation
│   │   ├── image_basic/              Basic image operations
│   │   ├── image_filter/             Spatial filtering
│   │   ├── image_format/             Format conversions
│   │   ├── info/                     Stream information tools
│   │   ├── ZernikePolyn/             Zernike polynomial basis
│   │   ├── linARfilterPred/          Linear AR predictive filter
│   │   ├── kdtree/                   k-d tree spatial indexing
│   │   ├── img_reduce/               Image frame reduction
│   │   └── psf/                      PSF analysis
│   │
│   └── cacao-src/ → ~/src/cacao       ← AO loop control (symlink)
│       ├── AOloopControl/            Central AO loop engine
│       ├── AOloopControl_DM/         Deformable mirror control
│       ├── AOloopControl_IOtools/    I/O and telemetry
│       ├── AOloopControl_acquireCalib/ Calibration acquisition
│       ├── AOloopControl_PredictiveControl/
│       ├── AOloopControl_compTools/  Computation tools
│       ├── AOloopControl_perfTest/   Performance testing
│       ├── computeCalib/             Calibration computation
│       └── pyramidWFStools/          Pyramid WFS utilities
│
├── scripts/                           ← Shell scripts (milk-*)
├── docs/                              ← Documentation
├── cmake/                             ← CMake helpers
└── _build/                            ← Build output
```

______________________________________________________________________

## 6. Data Flow

A typical real-time pipeline looks like this:

```mermaid
sequenceDiagram
    participant CAM as Camera Driver
    participant SHM as /dev/shm/
    participant WFS as WFS Compute
    participant DM as DM Command
    participant MON as milk-streamCTRL

    CAM->>SHM: Write frame → wfs_raw.im.shm
    CAM->>SHM: Post semaphore
    SHM-->>WFS: Wakeup (sem)
    WFS->>SHM: Read wfs_raw
    WFS->>WFS: Compute corrections
    WFS->>SHM: Write → dm_cmd.im.shm
    WFS->>SHM: Post semaphore
    SHM-->>DM: Wakeup (sem)
    DM->>DM: Apply to hardware

    Note over MON,SHM: milk-streamCTRL monitors all streams
    MON->>SHM: Inspect frame rates
```

Each box in this pipeline is an independent process:

- Connected only through shared-memory streams
- Configured via its own FPS instance
- Monitored via processinfo heartbeats
- Running detached, its output in `NAME.fps.d/run.out`

______________________________________________________________________

## 7. Compute Units (Standalone Executables)

The fundamental building block is the **compute unit** — a self-contained executable that reads
input streams, applies computation, and writes output streams.

```text
┌─────────────────────────────────────────┐
│         Standalone Executable           │
│         (milk-fpsexec-*)                │
│                                         │
│  ┌─────────────┐  ┌──────────────────┐  │
│  │ FPS Params   │  │ processinfo      │  │
│  │ (shared mem) │  │ (heartbeat)      │  │
│  └──────┬──────┘  └────────┬─────────┘  │
│         │                  │            │
│  ┌──────▼──────────────────▼─────────┐  │
│  │         fpsexec()                 │  │
│  │    (pure computation core)        │  │
│  └──────┬───────────────────┬────────┘  │
│         │                   │           │
│    Read input           Write output    │
│    streams              streams         │
└─────────┼───────────────────┼───────────┘
          ▼                   ▼
    /dev/shm/*.im.shm   /dev/shm/*.im.shm
```

Compute units are `MILK_RUNNABLE` descriptors, described in the
[Programmer's Guide](programmers_guide.md#3-writing-a-compute-unit); template:
`src/milk_module_example/examplefunc_fps_cli_poc.c`.

They can run in two modes:

- **CLI mode**: loaded as a shared library inside `milk-cli`
- **Standalone mode**: independent binary (`milk-fpsexec-*`, `cacao-fpsexec-*`), see
  [FPS](../guide/fps.md#5-standalone-executables-fpsexec)

→ Details: [Programmer's Guide](programmers_guide.md)

______________________________________________________________________

## 8. Plugin System

`milk` uses a plugin architecture where additional functionality is compiled as shared libraries
with `-DMILK_NO_CLI` (`milk_add_runnable_module()`). Each plugin exports a declarative
`MILK_MODULE_RUNNABLES` table without linking `CLIcore`; at runtime, `libmilkscript` loads plugins
via `dlopen()` and registers their commands, while standalone `fpsexec` binaries link the plugin
library directly.

### milk-extra plugins

General-purpose libraries for signal processing, linear algebra, image manipulation, and statistics.

### cacao

A domain-specific plugin suite for **Adaptive Optics loop control**. Source code lives at
`plugins/cacao-src/` (a symlink to `~/src/cacao`). cacao modules depend on `milk-extra` plugins for
FFT, image processing, and optimization.

```mermaid
graph TD
    subgraph "milk core"
        ENGINE["Engine<br/>(ImageStreamIO, FPS,<br/>computeunit, procinfo, milkdata)"]
        COREMODS["Core Modules<br/>(arith, memory,<br/>tools, iofits)"]
        CLI["CLIcore / milkscript<br/>(loads modules via dlopen)"]
    end

    subgraph "milk-extra plugins"
        FFT["fft"]
        LINALG["linalgebra"]
        IMGPROC["image_*"]
        STAT["statistic"]
        OTHER["info, ZernikePolyn,<br/>linopt, kdtree, …"]
    end

    subgraph "cacao (AO)"
        AOLOOP["AOloopControl"]
        AODM["DM control"]
        AOIO["IO tools"]
        AOACQ["Calibration"]
    end

    ENGINE --> COREMODS
    COREMODS --> CLI
    COREMODS --> FFT
    COREMODS --> LINALG
    COREMODS --> IMGPROC
    COREMODS --> STAT
    COREMODS --> OTHER
    FFT -. "dlopen" .-> CLI
    LINALG -. "dlopen" .-> CLI
    IMGPROC -. "dlopen" .-> CLI
    STAT -. "dlopen" .-> CLI
    OTHER -. "dlopen" .-> CLI

    FFT --> AODM
    IMGPROC --> AODM
    STAT --> AOLOOP
    AOLOOP --> AODM
    AOLOOP --> AOIO
    AOLOOP --> AOACQ

    classDef core fill:#1a5276,stroke:#123,color:#fff
    classDef plugin fill:#7d3c98,stroke:#5a2,color:#fff
    classDef cacao fill:#d35400,stroke:#a00,color:#fff
    class ENGINE,COREMODS,CLI core
    class FFT,LINALG,IMGPROC,STAT,OTHER plugin
    class AOLOOP,AODM,AOIO,AOACQ cacao
```

→ Details: [Adding Plugins](../developer/plugins.md)

______________________________________________________________________

## 9. User Interfaces

| Tool                            | Purpose                                                                                                                         | Interacts with            |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `milk-cli`                      | Interactive shell for running commands, loading modules, scripting pipelines                                                    | FPS, Streams, processinfo |
| `milk-script` / `milk.bash`     | Script interpreter and plain-bash integration                                                                                   | FPS, Streams, processinfo |
| `milk-CTRL` (`milk-streamCTRL`) | Unified TUI dashboard for processes, FPS, and streams                                                                           | FPS, Streams, processinfo |
| `milk-fpsCTRL`                  | Engine-tier TUI dashboard for monitoring and editing FPS parameters                                                             | FPS, processinfo          |
| `milk-procCTRL`                 | Engine-tier TUI for process health monitoring                                                                                   | processinfo               |
| `milk-termview`                 | Terminal live stream and FITS image viewer                                                                                      | Streams                   |
| `milk-fpsexec-*`                | Standalone compute executables (one per function)                                                                               | FPS, Streams, processinfo |
| `milk-fps-*`                    | CLI utilities for FPS operations (`set`, `list`, `search`, `info`, `log`, `rm`, `runstart`, `runstop`, `confstart`, `confstop`) | FPS                       |

→ Details: [CLI Overview](../quickstart/CLI_Overview.md) · [Scripts Reference](../guide/scripts.md)

______________________________________________________________________

## 10. Multi-Host Operation

For distributed systems, `milk-fps-valkey` bridges local FPS shared memory to a central
[Valkey](https://valkey.io/) key-value store, enabling cross-host parameter sync with PubSub
notifications.

```text
Host A  ←──►  Valkey Server  ←──►  Host B
(FPS SHM)     (fps:hostA:*)        (FPS SHM)
              (fps:hostB:*)
```

→ Details: [Valkey Integration](../guide/valkey.md)

______________________________________________________________________

## 11. Document Map

| Document                                           | Scope                                               |
| -------------------------------------------------- | --------------------------------------------------- |
| **This document**                                  | System-level architecture overview                  |
| [Programmer's Guide](programmers_guide.md)         | Writing compute units, C API, CMake conventions     |
| [Dependency Graph](dependency_graph.md)            | Library-level build dependencies (mermaid diagrams) |
| [Unit Lifecycle](unit_lifecycle.md)                | How units start, stop and report their state        |
| [Streams](../guide/streams.md)                     | ImageStreamIO API, IMGID, semaphore model           |
| [FPS](../guide/fps.md)                             | Parameter types, fpsCTRL, fpsexec command line      |
| [Process Info](../guide/procinfo.md)               | Heartbeat API, loop profiling                       |
| [Performance Tuning](../operations/performance.md) | CPU pinning, RT scheduling, GPU, network            |
| [Debugging](../operations/debugging.md)            | GDB, unit output, common failures                   |
| [Valkey Integration](../guide/valkey.md)           | Multi-host parameter sync                           |
| [Build Tiers](../quickstart/build_tiers.md)        | Compilation tier configuration                      |
| [Adding Plugins](../developer/plugins.md)          | Plugin module creation guide                        |

______________________________________________________________________

← [Documentation Index](../index.md)
