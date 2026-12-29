---
tags:
  - scripts
  - cli
  - automation
---

# Scripts Reference

`milk` includes shell scripts for common operations. Scripts are installed to `bin/` alongside the
compiled executables.

See also: [Streams](streams.md) · [FPS](fps.md) · [FAQ](../quickstart/faq.md)

## 1. Session Commands vs `milk-*` Programs

| Family                            | Where to use                                                   | Examples                                                             |
| --------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------- |
| **module commands, `@` keywords** | in `milk-cli`, `milk-script`, or bash after `source milk.bash` | `mem.mk2Dim`, `iofits.loadfits`, `@get`, `@set`, `@calc`, `@waitfor` |
| **`milk-*` programs**             | standalone programs: TUIs, compute units, shell tools          | `milk-fpsCTRL`, `milk-streamCTRL`, `milk-fpsexec-*`, `milk-commands` |

The module commands, keywords, entity paths and calculator are documented in one place:
[Scripting](scripting.md).

## 2. Core Scripts (`scripts/`)

Installed from the root `CMakeLists.txt` into `bin/`:

| Script                   | Description                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| `milk.bash`              | Sourceable GNU Bash integration layer (module commands, `@` keywords, entities, calculator)             |
| `milk-env.sh`            | Sourceable environment switcher (`fdev`, `dev`, `status`)                                               |
| `milk-cc`                | Compile a `@calc` C extension (`.so`) or a `MILK_RUNNABLE` unit (executable) into the current directory |
| `milk-check`             | Verify installation (libraries, paths, SHM)                                                             |
| `milk-argparse`          | Argument parsing helper for milk scripts                                                                |
| `milk-script-std-config` | Standard configuration for milk scripts                                                                 |
| `milk-scriptexample`     | Example/template for writing new scripts                                                                |
| `milk-script-advanced`   | Advanced template combining bash & native milk-cli                                                      |
| `milk-exec`              | Execute a milk CLI command non-interactively                                                            |
| `milk-cli-all`           | Launch milk-cli on all accessible instances                                                             |
| `milk-commands`          | List the `milk-*` programs, one line each                                                               |
| `milk-completion.sh`     | Bash tab-completion for milk commands                                                                   |
| `milk-demopipeline`      | Start a 9-unit demonstration pipeline (a milk script)                                                   |
| `merge3DfitsTelemetry`   | Merge 3D FITS telemetry cubes                                                                           |
| `waitforfile`            | Block until a specified file appears                                                                    |

Installed from `scripts/commands.d/` into `share/milk/commands.d/` (sourced automatically by
`milk.bash`, `milk-cli`, and `milk-script`):

| Script         | Description                                                                                                          |
| -------------- | -------------------------------------------------------------------------------------------------------------------- |
| `fpspipe.bash` | `fpspipe.*` pipeline lifecycle commands (`workdir`, `loadfits`, `init`, `setparams`, `commit`, `status`, `teardown`) |

Installed from `src/cli/overview/scripts/` into `bin/`:

| Script            | Description                                                |
| ----------------- | ---------------------------------------------------------- |
| `milk-setup-caps` | Grant `CAP_PERFMON` perf-counter capability to `milk-CTRL` |

## 3. Stream Utilities (`scripts/`)

| Script               | Description                                |
| -------------------- | ------------------------------------------ |
| `milk-FITS2shm`      | Load a FITS file into shared memory        |
| `milk-cubeslice2shm` | Extract a slice from a FITS cube into SHM  |
| `milk-streamlink`    | Create symbolic links to stream SHM files  |
| `milk-shm2FITSloop`  | Continuously save SHM stream to FITS files |

## 4. Logging Scripts (`scripts/`)

| Script             | Description                    |
| ------------------ | ------------------------------ |
| `milk-logshim`     | Start logging a stream to disk |
| `milk-logshimkill` | Kill a running log process     |
| `milk-logshimon`   | Enable logging for a stream    |
| `milk-logshimoff`  | Disable logging for a stream   |
| `milk-logshimstat` | Show logging status            |

## 5. Image Utilities (`scripts/`)

| Script              | Description                           |
| ------------------- | ------------------------------------- |
| `milk-cr2tofits`    | Convert Canon RAW (CR2) files to FITS |
| `milk-fitsheader`   | Display FITS file header              |
| `milk-images-merge` | Merge multiple FITS images            |

## 6. FPS Scripts (`src/engine/libfps/scripts/`)

| Script               | Description                                       |
| -------------------- | ------------------------------------------------- |
| `milk-latency-audit` | Profile latency, cache misses, and IRQ affinities |

## 7. milk-script Payloads (`share/milk/scripts/`)

These are `.milk` files evaluated by `milk-script` (or `milk-cli`). They are installed as **data
files** (no execute bit) under `share/milk/scripts/`:

```bash
milk-script $MILK_INSTALLDIR/share/milk/scripts/makecircleofdisks.milk \
            [ndisks] [disk_radius] [circle_radius] [image_size] [output_name]
```

| Script                   | Description                                  |
| ------------------------ | -------------------------------------------- |
| `makecircleofdisks.milk` | Generate a procedural ring of circular disks |

## 8. COREMOD Scripts

### 8.1. COREMOD_memory (`src/coremods/COREMOD_memory/scripts/`)

| Script                   | Description                             |
| ------------------------ | --------------------------------------- |
| `milk-semloopspeed`      | Benchmark semaphore loop speed          |
| `milk-shmimave`          | Compute running average of a SHM stream |
| `milk-shmimcopy-semtrig` | Copy stream on semaphore trigger        |
| `milk-shmimpoke`         | Write test pattern to a SHM image       |
| `milk-shmimpoke-semtrig` | Poke SHM image on semaphore trigger     |
| `milk-streamFITSlog`     | Log a stream to FITS files (a unit)     |
| `milk-nettransmit`       | Transmit SHM stream over network        |

### 8.2. COREMOD_arith (`src/coremods/COREMOD_arith/scripts/`)

| Script                        | Description                       |
| ----------------------------- | --------------------------------- |
| `milk-fpslistadd-SCICROPMASK` | Add science crop mask to FPS list |
| `milk-fpslistadd-WFSCROPMASK` | Add WFS crop mask to FPS list     |

______________________________________________________________________

## 9. Usage Examples

### Loading a FITS file into shared memory

```bash
$ milk-FITS2shm exec myimage.fits @S:mystream
```

This creates the shared memory stream `mystream` from the FITS file `myimage.fits`. Other processes
can then connect to `mystream` via `ImageStreamIO`. The `@S:` prefix is required: without it the
image would stay in the command's own memory, gone when it exits, so the command refuses it.

### Benchmarking semaphore speed

```bash
$ milk-semloopspeed
```

Measures the round-trip semaphore post/wait latency. Typical values on modern hardware exceed 100
kHz.

### Logging a stream to disk

```bash
# Start logging stream "wfs" to FITS files
$ milk-logshim wfs

# Check logging status
$ milk-logshimstat

# Stop logging
$ milk-logshimkill wfs
```

### Streaming a FITS cube slice into shared memory

```bash
$ milk-cubeslice2shm mycube.fits 0 myslice
```

Extracts slice 0 from the FITS cube and writes it to the shared memory stream `myslice`.

______________________________________________________________________

← [Documentation Index](../index.md)
