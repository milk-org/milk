# Example 03: ImageStreamIO + ProcessInfo + FPS

Two compute units written as `MILK_RUNNABLE` descriptors, the form every milk and cacao unit uses
(see `src/engine/libcomputeunit/milk_runnable.h`):

- **Writer** (`writer.c`): writes a scrolling 2D sine/cosine pattern to `stream03`, at about 100 Hz.
- **Processor** (`processor.c`): at each `stream03` frame, copies the `[roi_size x roi_size]`
  region starting at column `off_x` to `stream03_proc`. Its configuration check clamps `off_x`
  and `roi_size` to the input width.

Each file declares its parameters once (`MILK_PARAMS_DEFINE`), its compute function (a
`MILK_PROCINFO_*` loop) and its descriptor. The same descriptor serves two front ends:

- the milk CLI, through the module registry of `example03fps_module.c` (`MILK_MODULE_RUNNABLES`);
- an fpsexec, through its `EXPORT_FPSEXEC` line and `fpsexec_main.c`.

## Files

- `writer.c`, `processor.c`: the two runnables.
- `example03fps_module.c`: the module registry of `example03fps.so`.
- `fpsexec_main.c`: the `main()` of an fpsexec, built once per runnable. In-tree modules get it
  generated from their `EXPORT_FPSEXEC` lines (`cmake/milk_runnable.cmake`); that helper is not
  installed, so this out-of-tree example writes it.
- `CMakeLists.txt`: builds against an installed milk (`/usr/local/milk`), with headers from this
  source tree.

## Build

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

This produces `example03fps.so`, `milk-fpsexec-example03-writer` and
`milk-fpsexec-example03-processor`.

## Run as fpsexecs

```bash
cd build
./milk-fpsexec-example03-writer    fpsinit -procinfo
./milk-fpsexec-example03-processor fpsinit -procinfo
./milk-fpsexec-example03-writer    -loopd 0.001 writer03:runstart
./milk-fpsexec-example03-processor -loops processor03:runstart     # in another terminal
```

`-tmux` runs a command in the unit's tmux session instead; `confstart` starts the configuration
loop that runs the processor's check.

## Run from the milk CLI

```bash
milk
milk > soload ./build/example03fps.so
milk > ex03.writer03
milk > ex03.processor03
```

## Monitor and control

`milk-fpsCTRL` shows both FPSs; parameters can be changed while the units run.
