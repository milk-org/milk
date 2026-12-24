[![License: LGPL v3](https://img.shields.io/badge/License-LGPL%20v3-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)
[![REUSE status](https://api.reuse.software/badge/github.com/milk-org/milk)](https://api.reuse.software/info/github.com/milk-org/milk)
[![Documentation](https://img.shields.io/badge/docs-milk--org.github.io-blue?logo=readthedocs)](https://milk-org.github.io/milk/)

Latest Version: [![latesttag](https://img.shields.io/github/tag/milk-org/milk.svg)](https://github.com/milk-org/milk/tree/master)

| Branch   | Build                                                                                                                                                              | Docker Deployment                                                                                                                                                                | Activity                                                                        |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| **main** | [![CMake badge](https://github.com/milk-org/milk/actions/workflows/cmake.yml/badge.svg?branch=main)](https://github.com/milk-org/milk/actions/workflows/cmake.yml) | [![CMake badge](https://github.com/milk-org/milk/actions/workflows/docker-image.yml/badge.svg?branch=main)](https://github.com/milk-org/milk/actions/workflows/docker-image.yml) | ![lastcommit](https://img.shields.io/github/last-commit/milk-org/milk/main.svg) |
| **dev**  | [![CMake badge](https://github.com/milk-org/milk/actions/workflows/cmake.yml/badge.svg?branch=dev)](https://github.com/milk-org/milk/actions/workflows/cmake.yml)  | [![CMake badge](https://github.com/milk-org/milk/actions/workflows/docker-image.yml/badge.svg?branch=dev)](https://github.com/milk-org/milk/actions/workflows/docker-image.yml)  | ![lastcommit](https://img.shields.io/github/last-commit/milk-org/milk/dev.svg)  |

[![Docs Lint](https://github.com/milk-org/milk/actions/workflows/docs-lint.yml/badge.svg)](https://github.com/milk-org/milk/actions/workflows/docs-lint.yml)

Code metrics (dev branch) :
[![CodeScene Code Health](https://codescene.io/projects/14777/status-badges/code-health)](https://codescene.io/projects/14777)
[![CodeScene System Mastery](https://codescene.io/projects/14777/status-badges/system-mastery)](https://codescene.io/projects/14777)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/1c9a67a8529340359a2047eba5c971bf)](https://www.codacy.com/gh/milk-org/milk/dashboard?utm_source=github.com&utm_medium=referral&utm_content=milk-org/milk&utm_campaign=Badge_Grade)
[![CodeFactor](https://www.codefactor.io/repository/github/milk-org/milk/badge)](https://www.codefactor.io/repository/github/milk-org/milk)

______________________________________________________________________

The development of MILK and CACAO is supported by the National Science Foundation under award 2410616 (CSSI program)

______________________________________________________________________

# Milk

milk-core for **milk** package

> **📖 [Documentation](https://milk-org.github.io/milk/)** · **🚀 [Getting Started](https://milk-org.github.io/milk/quickstart/compile/)**

## _Looking for something else?_

[CACAO Github repository](https://www.github.com/cacao-org/cacao) | [CACAO Documentation](https://cacao-org.github.io/docs/)

[ImageStreamIO core library](https://www.github.com/milk-org/imagestreamio)

## Contents

Module includes key frameworks:

- [**Image streams**](docs/guide/streams.md) — low-latency shared memory streams
- [**processinfo**](docs/guide/procinfo.md) — process management and control
- [**Function Parameter Structure (FPS)**](docs/guide/fps.md) — reading/writing function parameters, standalone command line.
- [**milk-CTRL**](docs/guide/milk-CTRL.md) — terminal dashboard of the streams, FPS and processes, with their links and CONTROL-mode actions

For a comprehensive guide, see the [Documentation Index](docs/index.md).

## Build

Minimal build (see [Installation](docs/quickstart/compile.md) for dependencies,
download, and build tiers):

```bash
$ git submodule update --init
$ mkdir _build && cd _build
$ cmake .. && make -j$(nproc) && sudo make install
```

### Python packages

pyMilk (stream, FPS and processinfo bindings) and `milk` (pipelines) live in `python/`:

```bash
$ PYMILK_ENGINE=SYSTEM pip install python/pyMilk   # against the milk installed above
$ pip install -e python/                          # optional: milk pipelines
```

`PYMILK_ENGINE=BUNDLED` builds pyMilk without a milk install. See
[pyMilk: Installation](docs/guide/pyMilk.md#1-installation).

### CMake options

| Option         | Default | Description                                       |
| -------------- | ------- | ------------------------------------------------- |
| `USE_COREMODS` | ON      | Build core modules (COREMOD\_\*)                  |
| `USE_CFITSIO`  | ON      | Build FITS I/O (requires cfitsio)                 |
| `USE_CLI`      | ON      | Build interactive CLI (`milk-cli`), TUI, scripts  |
| `USE_READLINE` | ON      | Enable readline for CLI input                     |
| `USE_GSL`      | ON      | Enable GSL for plugins                            |
| `USE_CUDA`     | OFF     | Enable CUDA GPU acceleration                      |

### Environment variables

Set in `.bashrc` or equivalent:

| Variable          | Example               | Purpose                 |
| ----------------- | --------------------- | ----------------------- |
| `MILK_ROOT`       | `/home/user/src/milk` | Source code directory   |
| `MILK_INSTALLDIR` | `/usr/local/milk`     | Installation directory  |
| `MILK_SHM_DIR`    | `/milk/shm`           | Shared memory directory |

### Verify installation

```bash
$ milk-check
```

## Interactive tutorial

Pre-requisites: tmux, nnn

```bash
$ milk-tutorial
```

## Adding plugins

Compile with cacao plugins:

```bash
$ ./fetch_cacao_dev.sh
$ ./compile.sh $PWD/local
```

Compile with coffee plugins:

```bash
$ ./fetch_coffee_dev.sh
$ ./compile.sh $PWD/local
```
