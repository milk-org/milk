# Dependency Graph

<!-- prettier-ignore -->

!!! note

    Generated from CMakeLists.txt. See [Build Tiers](../quickstart/build_tiers.md) for cmake
    commands.

## Legend

| Color               | Meaning                         |
| ------------------- | ------------------------------- |
| ⚫ Grey             | External library                |
| 🔵 Dark blue        | Engine tier                     |
| 🔵 Light blue       | Framework                       |
| 🟢 Green            | Core modules                    |
| 🟢 Green dashed     | cfitsio-dependent (USE_CFITSIO) |
| 🟣 Purple           | Plugins                         |
| 🟠 Orange           | Cacao modules                   |
| 🟡 Gold             | Executables                     |
| `-.->` dashed arrow | Conditional link                |

______________________________________________________________________

## 1. Core Stack

```mermaid
graph TD
    CFITSIO["cfitsio"]:::ext
    READLINE["readline"]:::ext
    TREESITTER["tree-sitter"]:::ext

    subgraph engine ["Engine Tier — Linux"]
        ISIO["ImageStreamIO"]:::core
        COMMON["milkcommon"]:::core
        PROCINFO["milkprocessinfo"]:::core
        FPS["milkfps"]:::core
        COMPUTEUNIT["milkcomputeunit"]:::core
        MILKDATA["milkdata"]:::core
    end

    subgraph coremods ["Core Tier — USE_COREMODS"]
        ARITH["milkCOREMODarith"]:::coremod
        MEMORY["milkCOREMODmemory"]:::coremod
        TOOLS["milkCOREMODtools"]:::coremod
    end

    IOFITS["milkCOREMODiofits"]:::coremod_fits

    subgraph calctier ["Calculator & JIT Tier — USE_CALC"]
        PROP["milkprop"]:::fw
        CALC["milkcalc (AST + C JIT)"]:::fw
    end

    MILKSCRIPT["milkscript"]:::fw
    MILKBASH["milkbash"]:::fw
    CLICORE["CLIcore"]:::fw

    FPSCTRL["milk-fpsCTRL"]:::exe
    PROCCTRL["milk-procCTRL"]:::exe
    MILKCTRLMODEL["milkctrl_model"]:::fw
    MILKCTRL["milk-CTRL"]:::exe
    MILKCLI["milk-cli"]:::exe
    MILKSCRIPTEXE["milk-script / milk-call"]:::exe
    CALCEXE["milk-fpsexec-milk-calc"]:::exe
    TERMVIEW["milk-termview"]:::exe
    MILKEXE["milk-fpsexec-*"]:::exe
    CACAOEXE["cacao-fpsexec-*"]:::exe
    FPSTOOLS["milk-fps-set/list/..."]:::exe

    ISIO -.->|headers only| CFITSIO
    COMMON
    PROCINFO --> ISIO
    PROCINFO --> COMMON
    FPS --> ISIO
    FPS --> PROCINFO
    FPS --> COMMON
    MILKDATA --> ISIO
    MILKDATA --> COMMON
    COMPUTEUNIT --> FPS
    COMPUTEUNIT --> MILKDATA
    COMPUTEUNIT --> PROCINFO
    COMPUTEUNIT --> COMMON
    COMPUTEUNIT --> ISIO

    IOFITS --> FPS
    IOFITS --> COMPUTEUNIT
    IOFITS --> CFITSIO
    ARITH --> MEMORY
    ARITH --> FPS
    ARITH --> COMPUTEUNIT
    ARITH -.->|USE_CFITSIO| IOFITS
    ARITH -.->|USE_CFITSIO| CFITSIO
    MEMORY --> FPS
    MEMORY --> MILKDATA
    MEMORY --> COMPUTEUNIT
    MEMORY -.->|USE_CFITSIO| IOFITS
    MEMORY -.->|USE_CFITSIO| CFITSIO
    TOOLS --> FPS
    TOOLS --> COMPUTEUNIT
    PROP --> COMPUTEUNIT
    PROP --> FPS
    PROP --> PROCINFO
    PROP --> MILKDATA
    CALC --> PROP
    CALC --> ARITH
    CALC --> MEMORY

    MILKSCRIPT --> CALC
    MILKSCRIPT --> PROP
    MILKSCRIPT --> ARITH
    MILKSCRIPT --> MEMORY
    MILKSCRIPT --> TOOLS
    MILKSCRIPT -.->|USE_CFITSIO| IOFITS
    MILKSCRIPT --> COMPUTEUNIT
    MILKSCRIPT --> FPS
    MILKSCRIPT --> PROCINFO
    MILKSCRIPT --> MILKDATA

    MILKBASH --> PROP
    MILKBASH --> COMPUTEUNIT
    MILKBASH --> FPS
    MILKBASH --> PROCINFO
    MILKBASH --> MILKDATA

    CLICORE --> MILKSCRIPT
    CLICORE --> ARITH
    CLICORE -.->|USE_CFITSIO| IOFITS
    CLICORE --> MEMORY
    CLICORE --> TOOLS
    CLICORE --> COMPUTEUNIT
    CLICORE --> FPS
    CLICORE --> MILKDATA
    CLICORE --> PROCINFO
    CLICORE --> COMMON
    CLICORE -.->|USE_READLINE| READLINE
    CLICORE -.->|USE_TREESITTER| TREESITTER
    CLICORE -.->|USE_CFITSIO| CFITSIO

    FPSCTRL --> COMPUTEUNIT
    FPSCTRL --> FPS
    FPSCTRL --> PROCINFO
    FPSCTRL --> ISIO
    PROCCTRL --> PROCINFO
    PROCCTRL --> ISIO
    MILKCTRLMODEL --> FPS
    MILKCTRLMODEL --> COMPUTEUNIT
    MILKCTRLMODEL --> PROCINFO
    MILKCTRLMODEL --> ISIO
    MILKCTRLMODEL --> MILKDATA
    MILKCTRL --> MILKCTRLMODEL
    MILKCLI --> CLICORE
    MILKSCRIPTEXE --> MILKSCRIPT
    CALCEXE --> CALC
    TERMVIEW --> ISIO
    MILKEXE --> COMPUTEUNIT
    CACAOEXE --> COMPUTEUNIT
    FPSTOOLS --> FPS

    classDef ext fill:#566573,stroke:#333,color:#fff
    classDef core fill:#1a5276,stroke:#123,color:#fff
    classDef fw fill:#2e86c1,stroke:#1a5,color:#fff
    classDef coremod fill:#1e8449,stroke:#145,color:#fff
    classDef coremod_fits fill:#27ae60,stroke:#145,color:#fff,stroke-dasharray: 5 5
    classDef exe fill:#b7950b,stroke:#a80,color:#000
```

______________________________________________________________________

## 2. Plugins & Cacao (`USE_PLUGINS`)

> Built when `USE_COREMODS=ON` and `USE_PLUGINS=ON`. Plugins sit in their own tier above Core
> (parallel to `milkcalc`/JIT): every plugin and cacao module is compiled with `-DMILK_NO_CLI`
> (`milk_add_runnable_module()`) and links the runnable base libraries (`milkfps`, `milkcomputeunit`,
> `milkprocessinfo`, `ImageStreamIO`, `milkdata`, `milkCOREMOD*`) — **never** `milkcalc` or `CLIcore`.

```mermaid
graph TD
    RUNNABLE["Runnable Base<br/>(milkcomputeunit + milkCOREMOD*)"]:::coremod
    OPENBLAS["OpenBLAS / MKL"]:::ext
    LAPACKE["LAPACKE"]:::ext
    FFTW["FFTW"]:::ext

    subgraph milkplugins ["milk-extra plugins"]
        FFT["milkfft"]:::plugin
        LINALG["milklinalgebra"]:::plugin
        LINOPT["milklinoptimtools"]:::plugin
        STAT["milkstatistic"]:::plugin
        IMGGEN["milkimagegen"]:::plugin
        IMGBASIC["milkimagebasic"]:::plugin
        IMGFILT["milkimagefilter"]:::plugin
        IMGFMT["milkimageformat"]:::plugin
        INFO["milkinfo"]:::plugin
        ZERNIKE["milkZernikePolyn"]:::plugin
        LINARPRED["milklinARfilterPred"]:::plugin
        KDTREE["milkkdtree"]:::plugin
        IMREDUCE["milkimgreduce"]:::plugin
        PSF["milkpsf"]:::plugin
    end

    subgraph cacaomods ["cacao modules"]
        AOLOOP["cacaoAOloopControl"]:::cacao
        AODM["cacaoAOloopControlDM"]:::cacao
        AOIO["cacaoAOloopControlIOtools"]:::cacao
        AOACQ["cacaoAOloopControlacquireCalib"]:::cacao
        AOPC["cacaoAOloopControlPredictiveControl"]:::cacao
        AOCT["cacaoAOloopControlcompTools"]:::cacao
        AOPT["cacaoAOloopControlperfTest"]:::cacao
        COMPCALIB["cacaocomputeCalib"]:::cacao
        PYRWFS["cacaopyramidWFStools"]:::cacao
    end

    FFT --> RUNNABLE
    FFT --> FFTW
    LINALG --> RUNNABLE
    LINALG --> OPENBLAS
    LINALG -.-> LAPACKE
    LINOPT --> RUNNABLE
    LINOPT --> OPENBLAS
    LINOPT --> LAPACKE
    STAT --> RUNNABLE
    IMGGEN --> RUNNABLE
    IMGGEN --> STAT
    IMGBASIC --> RUNNABLE
    IMGBASIC --> IMGFILT
    IMGFILT --> RUNNABLE
    IMGFILT --> FFT
    IMGFMT --> RUNNABLE
    IMGFMT -.-> IMGFILT
    INFO --> RUNNABLE
    ZERNIKE --> RUNNABLE
    ZERNIKE --> IMGGEN
    LINARPRED --> RUNNABLE
    LINARPRED --> LINALG
    LINARPRED --> OPENBLAS
    KDTREE --> RUNNABLE
    IMREDUCE --> RUNNABLE
    PSF --> RUNNABLE

    AOLOOP --> RUNNABLE
    AOLOOP --> LINOPT
    AODM --> RUNNABLE
    AODM --> FFT
    AODM --> IMGGEN
    AODM --> IMGFILT
    AODM --> STAT
    AODM --> AOLOOP
    AOIO --> RUNNABLE
    AOIO --> INFO
    AOIO --> STAT
    AOIO --> AOLOOP
    AOACQ --> RUNNABLE
    AOACQ --> INFO
    AOACQ --> AOLOOP
    AOPC --> RUNNABLE
    AOPC --> LINOPT
    AOPC --> AOLOOP
    AOCT --> RUNNABLE
    AOCT --> AOLOOP
    AOPT --> RUNNABLE
    AOPT --> STAT
    AOPT --> AOLOOP
    COMPCALIB --> RUNNABLE
    COMPCALIB --> INFO
    COMPCALIB --> LINOPT
    COMPCALIB --> STAT
    COMPCALIB --> ZERNIKE
    COMPCALIB --> AOLOOP
    COMPCALIB --> OPENBLAS
    PYRWFS --> RUNNABLE
    PYRWFS --> INFO
    PYRWFS --> AOLOOP

    classDef ext fill:#566573,stroke:#333,color:#fff
    classDef coremod fill:#1e8449,stroke:#145,color:#fff
    classDef plugin fill:#7d3c98,stroke:#5a2,color:#fff
    classDef cacao fill:#d35400,stroke:#a00,color:#fff
```

______________________________________________________________________

## 3. Standalone Executables (`fpsexec`)

> Generated `milk-fpsexec-*` and `cacao-fpsexec-*` binaries never link `CLIcore`; they link their
> module library and the runnable base libraries directly.

```mermaid
graph TD
    CFITSIO["cfitsio"]:::ext
    ISIO["ImageStreamIO"]:::core
    PROCINFO["milkprocessinfo"]:::core
    FPS["milkfps"]:::core
    MILKDATA["milkdata"]:::core
    FPSSA["milkcomputeunit"]:::core

    subgraph corecomp ["COREMOD libraries"]
        ARITH_C["milkCOREMODarith"]:::compute
        IOFITS_C["milkCOREMODiofits"]:::compute_fits
        MEMORY_C["milkCOREMODmemory"]:::compute
        TOOLS_C["milkCOREMODtools"]:::compute
    end

    subgraph plugcomp ["plugin libraries"]
        FFT_C["milkfft"]:::plugcomp
        IMGGEN_C["milkimagegen"]:::plugcomp
        IMGBASIC_C["milkimagebasic"]:::plugcomp
        IMGFILT_C["milkimagefilter"]:::plugcomp
        STAT_C["milkstatistic"]:::plugcomp
    end

    MILKEXE["milk-fpsexec-*"]:::exe
    CACAOEXE["cacao-fpsexec-*"]:::exe
    CACAOEXE_P["cacao-fpsexec-* with plugins"]:::exe
    FPSTOOLS["milk-fps-set/list/..."]:::exe

    ISIO -.->|headers only| CFITSIO
    PROCINFO --> ISIO
    FPS --> PROCINFO
    MILKDATA --> ISIO
    FPSSA --> FPS
    FPSSA --> MILKDATA

    IOFITS_C --> CFITSIO
    IOFITS_C --> FPS
    ARITH_C --> FPS
    ARITH_C -.->|USE_CFITSIO| IOFITS_C
    MEMORY_C --> FPS
    MEMORY_C -.->|USE_CFITSIO| IOFITS_C
    MEMORY_C -.->|USE_CFITSIO| CFITSIO
    TOOLS_C --> FPS

    FFT_C --> MEMORY_C
    FFT_C -.->|USE_CFITSIO| IOFITS_C
    IMGGEN_C --> MEMORY_C
    IMGGEN_C -.->|USE_CFITSIO| IOFITS_C
    IMGBASIC_C --> MEMORY_C
    IMGBASIC_C --> IMGFILT_C
    IMGBASIC_C -.->|USE_CFITSIO| IOFITS_C
    IMGFILT_C --> MEMORY_C
    IMGFILT_C --> FFT_C
    IMGFILT_C -.->|USE_CFITSIO| IOFITS_C
    STAT_C --> MEMORY_C
    STAT_C -.->|USE_CFITSIO| IOFITS_C
    IMGGEN_C --> STAT_C

    MILKEXE --> FPSSA
    MILKEXE --> ARITH_C
    MILKEXE --> MEMORY_C
    MILKEXE --> TOOLS_C
    MILKEXE -.->|USE_CFITSIO| IOFITS_C
    CACAOEXE --> FPSSA
    CACAOEXE --> ARITH_C
    CACAOEXE --> MEMORY_C
    CACAOEXE --> TOOLS_C
    CACAOEXE -.->|USE_CFITSIO| IOFITS_C
    CACAOEXE_P --> FPSSA
    CACAOEXE_P --> FFT_C
    CACAOEXE_P --> IMGGEN_C
    CACAOEXE_P --> IMGBASIC_C
    CACAOEXE_P --> IMGFILT_C
    FPSTOOLS --> FPS

    classDef ext fill:#566573,stroke:#333,color:#fff
    classDef core fill:#1a5276,stroke:#123,color:#fff
    classDef compute fill:#1e8449,stroke:#145,color:#fff
    classDef compute_fits fill:#27ae60,stroke:#145,color:#fff,stroke-dasharray: 5 5
    classDef plugcomp fill:#7d3c98,stroke:#5a2,color:#fff
    classDef exe fill:#b7950b,stroke:#a80,color:#000
```

______________________________________________________________________

## 4. Calculator & JIT Runtime (`USE_CALC`)

> Built when `USE_COREMODS=ON` and `USE_CALC=ON` (independent of `USE_PLUGINS` and `USE_CLI`).
> `milkcalc` compiles fused pixel/stencil/reduction expressions to C11 (`mc_emit.c`), caches
> shared objects in `$MILK_CALC_CACHE`, by default `~/.cache/milk/calc` (`mc_cc.c`, which
> also compiles user C extensions), and loads user C extensions (`milk_calc_ext.h`,
> `mc_ext_loader.c`).

```mermaid
flowchart LR
    EXPR[".calc expression\n(@calc / milk-fpsexec-milk-calc)"]:::fw
    EXTSRC["User C extension\n(-l file.c / file.so)"]:::fw
    PLAN["milkcalc Planner\n(mc_plan.c)"]:::fw
    PRESTAGE["Pre-stages\n(BLAS / LAPACK / FFTW / spatial)"]:::coremod
    EMIT["C11 Emitter & Hash\n(mc_emit.c + mc_cc.c)"]:::jit
    GCC["$MILK_CALC_CC + MILK_CC_FLAGS\n-shared -fPIC"]:::ext
    CACHE["~/.cache/milk/calc/\n(<key>.so & ext_<key>.so)"]:::jit
    EXEC["OpenMP L1-Tiled Executor\n(mc_exec.c -> ImageStreamIO)"]:::core

    EXPR --> PLAN
    PLAN --> PRESTAGE
    PLAN --> EMIT
    EMIT -->|cache miss| GCC
    GCC --> CACHE
    EMIT -->|cache hit| CACHE
    EXTSRC -->|".c"| GCC
    EXTSRC -->|".so"| CACHE
    CACHE -->|"dlopen + dlsym"| EXEC
    PRESTAGE --> EXEC

    classDef ext fill:#566573,stroke:#333,color:#fff
    classDef core fill:#1a5276,stroke:#123,color:#fff
    classDef coremod fill:#1e8449,stroke:#145,color:#fff
    classDef fw fill:#2e86c1,stroke:#1a5,color:#fff
    classDef jit fill:#9c640c,stroke:#7e5109,color:#fff
```

______________________________________________________________________

## 5. Build Tiers at a Glance

| Tier            | CMake flags                                                        | What is built                                                                                                   |
| --------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| **Engine**      | `-DUSE_COREMODS=OFF -DUSE_CLI=OFF`                                 | ImageStreamIO, milkcommon, milkprocessinfo, milkfps, milkcomputeunit, milkdata, `milk-fpsCTRL`, `milk-procCTRL` |
| **Core − FITS** | `-DUSE_CLI=OFF -DUSE_PLUGINS=OFF -DUSE_CALC=OFF -DUSE_CFITSIO=OFF` | Engine + COREMODs (arith, memory, tools) + core `fpsexec` binaries                                              |
| **Core**        | `-DUSE_CLI=OFF -DUSE_PLUGINS=OFF -DUSE_CALC=OFF`                   | Core − FITS + `COREMOD_iofits`                                                                                  |
| **Plugins**     | `-DUSE_CLI=OFF -DUSE_CALC=OFF`                                     | Core + `milk-extra` and `cacao` plugins + plugin `fpsexec` binaries                                             |
| **Calc & JIT**  | `-DUSE_CLI=OFF -DUSE_PLUGINS=OFF`                                  | Core + `milkprop` + `milkcalc` (JIT + `milk-fpsexec-milk-calc`)                                                 |
| **Standalone**  | `-DUSE_CLI=OFF`                                                    | Core + Plugins + Calc & JIT (all standalone `fpsexec` binaries, no CLI)                                         |
| **Full**        | _(defaults)_                                                       | Standalone + CLI (`milk-cli`, `milk-script`, `milk.bash`, `milk-CTRL`, `milk-termview`)                         |

```text
cfitsio (headers only, optional)
  ╌╌ ImageStreamIO                    ← Engine (Linux)
       ├─ milkdata      (+ milkcommon)
       └─ milkprocessinfo (+ milkcommon)
            └─ milkfps
                 └─ milkcomputeunit    (standalone runtime + milk-fpsCTRL / milk-procCTRL)
                      │
                      ├─ milkCOREMODarith  ─┐
                      ├─ milkCOREMODmemory ─┼─ Core       ← USE_COREMODS (+ milkCOREMODiofits with USE_CFITSIO)
                      └─ milkCOREMODtools  ─┘
                           │
                           ├─ Plugins (milk-extra, cacao) ← USE_PLUGINS (pure AOT C fpsexecs)
                           │
                           └─ milkprop + milkcalc (JIT)   ← USE_CALC (milk-fpsexec-milk-calc)
                                └─ CLIcore / milkscript   ← USE_CLI (full CLI & milk.bash)
```

______________________________________________________________________

## 6. Detailed Dependency Tables

<details markdown="1">
<summary><b>Engine Tier — Core Libraries</b></summary>

| Target          | Links to                                                      | Optional                |
| --------------- | ------------------------------------------------------------- | ----------------------- |
| ImageStreamIO   | _(none at link time)_                                         | cfitsio (headers), CUDA |
| milkcommon      | pthread                                                       |                         |
| milkprocessinfo | ImageStreamIO, milkcommon                                     |                         |
| milkfps         | ImageStreamIO, milkprocessinfo, milkcommon                    |                         |
| milkdata        | ImageStreamIO, milkcommon                                     |                         |
| milkcomputeunit | milkfps, milkdata, milkprocessinfo, milkcommon, ImageStreamIO |                         |

</details>

<details markdown="1">
<summary><b>Core Tier — COREMOD Libraries (`USE_COREMODS`)</b></summary>

| Target            | Links to                                                                              | Conditional                                                    |
| ----------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| milkCOREMODtools  | milkfps, milkcomputeunit, milkprocessinfo, ImageStreamIO, milkdata                    |                                                                |
| milkCOREMODmemory | milkfps, milkcomputeunit, milkprocessinfo, ImageStreamIO, milkdata                    | milkCOREMODiofits, cfitsio (USE_CFITSIO)                       |
| milkCOREMODarith  | milkCOREMODmemory, milkfps, milkcomputeunit, milkprocessinfo, ImageStreamIO, milkdata | milkCOREMODiofits, cfitsio (USE_CFITSIO), OpenMP, OpenBLAS/MKL |
| milkCOREMODiofits | milkfps, milkcomputeunit, milkprocessinfo, ImageStreamIO, milkdata, cfitsio           | _only built with USE_CFITSIO_                                  |

</details>

<details markdown="1">
<summary><b>Calculator & JIT Tier (`USE_CALC`)</b></summary>

| Target   | Links to                                                                                           | Conditional                                      |
| -------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| milkprop | milkcomputeunit, milkfps, milkprocessinfo, milkdata, ImageStreamIO, milkcommon                     |                                                  |
| milkcalc | milkprop, milkCOREMODarith, milkCOREMODmemory, milkfps, milkcomputeunit, milkprocessinfo, milkdata | OpenMP, OpenBLAS/MKL, lapacke, fftw3/fftw3f, gcc |

</details>

<details markdown="1">
<summary><b>Framework & CLI Libraries (`USE_CLI`)</b></summary>

| Target     | Links to                                                                                                                           | Optional                                                                               |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| milkscript | milkcalc, milkprop, milkCOREMODarith, milkCOREMODmemory, milkCOREMODtools, milkfps, milkcomputeunit, milkdata, milkprocessinfo     | milkCOREMODiofits (USE_CFITSIO), cfitsio (USE_CFITSIO), OpenMP, OpenBLAS, MKL, lapacke |
| milkbash   | milkprop, milkfps, milkcomputeunit, milkprocessinfo, milkdata _(compiles scalar calc subset in-tree)_                              |                                                                                        |
| CLIcore    | milkscript, milkCOREMODarith, milkCOREMODmemory, milkCOREMODtools, milkfps, milkcomputeunit, milkdata, milkprocessinfo, milkcommon | milkCOREMODiofits (USE_CFITSIO), cfitsio, readline, tree-sitter, OpenMP                |

</details>

<details markdown="1">
<summary><b>Plugins — milk-extra</b></summary>

All plugins link the runnable base set (`milkfps`, `milkcomputeunit`, `milkprocessinfo`,
`ImageStreamIO`, `milkdata`, `milkCOREMODmemory`, `milkCOREMODtools`, `milkCOREMODarith`, and
`milkCOREMODiofits` when `USE_CFITSIO=ON`). Additional links per plugin:

| Target              | Additional Links         | Optional                    |
| ------------------- | ------------------------ | --------------------------- |
| milkfft             | fftw3, fftw3f            |                             |
| milklinalgebra      | OpenBLAS                 | CUDA, MKL, lapacke          |
| milklinoptimtools   | OpenBLAS, lapacke        | MKL                         |
| milkimagegen        | milkstatistic            |                             |
| milkstatistic       | _(runnable base)_        |                             |
| milkimagebasic      | milkimagefilter          | cfitsio                     |
| milkimagefilter     | milkfft                  | cfitsio                     |
| milkimageformat     | _(runnable base)_        | milkimagefilter, cfitsio    |
| milkinfo            | _(runnable base)_        |                             |
| milkZernikePolyn    | milkimagegen             | cfitsio                     |
| milklinARfilterPred | milklinalgebra, OpenBLAS | CUDA, MKL, lapacke, cfitsio |
| milkkdtree          | _(runnable base)_        |                             |
| milkimgreduce       | _(runnable base)_        | CUDA                        |
| milkpsf             | _(runnable base)_        | cfitsio                     |

</details>

<details markdown="1">
<summary><b>Plugins — Cacao Modules</b></summary>

All cacao modules link the runnable base set. Additional links per module:

| Target                              | Additional Links                                                                 | Optional                     |
| ----------------------------------- | -------------------------------------------------------------------------------- | ---------------------------- |
| cacaoAOloopControl                  | milklinoptimtools                                                                |                              |
| cacaoAOloopControlDM                | milkfft, milkimagegen, milkimagefilter, milkstatistic, cacaoAOloopControl        |                              |
| cacaoAOloopControlIOtools           | milkinfo, milkstatistic, cacaoAOloopControl                                      |                              |
| cacaoAOloopControlacquireCalib      | milkinfo, cacaoAOloopControl, milkCOREMODiofits                                  |                              |
| cacaoAOloopControlPredictiveControl | milklinoptimtools, cacaoAOloopControl                                            |                              |
| cacaoAOloopControlcompTools         | cacaoAOloopControl                                                               |                              |
| cacaoAOloopControlperfTest          | milkstatistic, cacaoAOloopControl                                                |                              |
| cacaocomputeCalib                   | milkinfo, milklinoptimtools, milkstatistic, milkZernikePolyn, cacaoAOloopControl | CUDA, OpenBLAS, MKL, lapacke |
| cacaopyramidWFStools                | milkinfo, cacaoAOloopControl                                                     |                              |

</details>

<details markdown="1">
<summary><b>Executables</b></summary>

| Target                                 | Links to                                                                            |
| -------------------------------------- | ----------------------------------------------------------------------------------- |
| milk-cli                               | CLIcore                                                                             |
| milk-script, milk-call                 | milkscript, milkprocessinfo, milkdata                                               |
| milk-fpsexec-milk-calc                 | milkcalc + fpsexec base                                                             |
| milk-fpsexec-milk-script               | milkscript + fpsexec base                                                           |
| milk-termview                          | ImageStreamIO                                                                       |
| milk-fpsCTRL                           | milkcomputeunit, milkfps, milkprocessinfo, ImageStreamIO                            |
| milk-procCTRL                          | milkprocessinfo, ImageStreamIO                                                      |
| milk-streamCTRL                        | a link to milk-CTRL (opens its streams view)                                        |
| milk-CTRL                              | milkctrl_model (milkfps, milkcomputeunit, milkprocessinfo, milkdata, ImageStreamIO) |
| milk-fps-list/search/set/track         | milkfps                                                                             |
| milk-fps-info                          | milkfps, ImageStreamIO, milkprocessinfo, milkdata                                   |
| milk-fps-init/wait/log/rm/conf\*/run\* | milkcomputeunit                                                                     |
| milk-stream-create/link/list/rm/wait   | ImageStreamIO                                                                       |

</details>

<details markdown="1">
<summary><b>fpsexec CMake Functions</b></summary>

Module `CMakeLists.txt` layout: [Programmer's Guide](programmers_guide.md#6-cmakeliststxt-conventions).

`milk_add_fpsexec_stubs()` (`cmake/milk_runnable.cmake`) generates one `<prefix>-fpsexec-<id>` per
`EXPORT_FPSEXEC` line of the module sources, linked to the module library and to the base link set:
`milkfps`, `milkcomputeunit`, `milkdata`, `milkprocessinfo`, `ImageStreamIO`, `milkCOREMODmemory`,
`milkCOREMODtools`, `milkCOREMODarith`, `milkCOREMODiofits` (`USE_CFITSIO`). Plugin libraries needed
by a unit are linked by the module itself.

When `USE_STATIC_LTO=ON`, `_static`-suffixed static archives (e.g. `milkCOREMODmemory_static`) of
these libraries are linked instead, enabling cross-module Link-Time Optimization. See
[PGO & LTO](../operations/pgo.md).

</details>

______________________________________________________________________

← [Documentation Index](../index.md)
