# FAQ & Troubleshooting

Common issues and solutions when building, installing, and running `milk`.

______________________________________________________________________

## 1. Installation

??? faq "CMake cannot find cfitsio"

    ```text
    Could NOT find CFITSIO
    ```

    **Solution:** Install the development headers:

    === "Ubuntu/Debian"

        ```bash
        sudo apt-get install libcfitsio-dev
        ```

    === "CentOS/RHEL"

        ```bash
        sudo yum install cfitsio-devel
        ```

    Or build without cfitsio:

    ```bash
    cmake .. -DUSE_CFITSIO=OFF
    ```

    See [Build Tiers](build_tiers.md) and [Compile Instructions](compile.md) for
    details.

??? faq "Build fails with missing readline"

    ```text
    fatal error: readline/readline.h: No such file or directory
    ```

    **Solution:** Install the development headers, disable readline, or build without CLI:

    === "Install headers"

        ```bash
        sudo apt-get install libreadline-dev
        ```

    === "Disable readline (keep CLI)"

        ```bash
        cmake .. -DUSE_READLINE=OFF
        ```

    === "Build standalone-only (No CLI)"

        ```bash
        cmake .. -DUSE_CLI=OFF
        ```

??? faq "Library not found at runtime"

    ```text
    error while loading shared libraries: libImageStreamIO.so
    ```

    This generally relates to a stray legacy install. Try to locate and remove/isolate it.
    The modern installation of milk does not require manipulating the linker path.

______________________________________________________________________

## 2. Shared Memory

See also: [Streams](../guide/streams.md)

??? faq "Permission denied when accessing /milk/shm"

    ```text
    Cannot open /milk/shm/stream.im.shm: Permission denied
    ```

    **Solution:** Ensure the SHM directory exists and is writable:

    ```bash
    sudo mkdir -p /milk/shm
    sudo chmod 1777 /milk/shm
    ```

    For best performance, mount as tmpfs:

    ```bash
    echo "tmpfs /milk/shm tmpfs rw,nosuid,nodev" | sudo tee -a /etc/fstab
    sudo mount /milk/shm
    ```

??? faq "Stale shared memory files"

    Old `.im.shm` files from crashed processes can interfere.

    **Solution:**

    ```bash
    milk-shmimpurge              # (1)!
    milk-stream-rm <streamname>  # (2)!
    ```

    1. Remove all stale SHM files.
    2. Remove a specific stream.

??? faq "SHM directory location"

    The default shared memory directory is `/milk/shm`. Override with:

    ```bash
    export MILK_SHM_DIR=/path/to/custom/shmdir
    ```

______________________________________________________________________

## 3. FPS / Process Control

See also: [FPS](../guide/fps.md) · [Process Info](../guide/procinfo.md)

??? faq "FPS process won't start — \"FPS already exists\""

    ```text
    ERROR: FPS already exists
    ```

    **Solution:** Remove the stale FPS, then retry:

    ```bash
    milk-fps-rm <fpsname>
    ```

??? faq "milk-fpsCTRL shows no processes"

    Ensure the processinfo SHM directory exists and processes are registered:

    ```bash
    ls $MILK_SHM_DIR/proc.*.shm   # (1)!
    milk-procinfo-list             # (2)!
    ```

    1. Check for processinfo files
    2. Scan for processes

??? faq "A unit does not start"

    `runstart` (or `confstart`) prints why the worker failed and exits with status 1; status 124
    means it was not ready within the timeout (`--timeout S`) and keeps starting:

    1. Read what it printed: `milk-fps-log NAME` (`run.out`), and `NAME.fps.d/run.info`.
    2. Check its state: `milk-fps-list`.
    3. Run it in the foreground to watch it start: `<fpsexec> -n NAME run`.

______________________________________________________________________

## 4. CLI

See also: [CLI Reference](../guide/CLIcore.md)

??? faq "milk-cli prompt jumps to bottom of terminal"

    This can happen when the startup banner clears the screen.

    **Solution:** This is a known cosmetic issue. The prompt will stabilize after the first command.

??? faq "Command not found — \"Unknown command\""

    ```text
    Unknown command: mycommand
    ```

    **Solution:** Check that the module is loaded:

    ```text
    milk-cli > @module list            # (1)!
    milk-cli > @help -k mycommand      # (2)!
    ```

    1. List all loaded modules
    2. Search for a command

    If the module is a plugin, ensure it was compiled and the `.so` file is in the library path.

______________________________________________________________________

## 5. Performance

??? faq "Real-time scheduling"

    For latency-critical applications (AO loops), give a unit a real-time priority with
    `.procinfo.RTprio`, or start a shell with one:

    ```bash
    milk-cli -p 90
    ```

    Either needs a permission milk cannot grant itself: see
    [Performance Tuning, 3.2 Permissions](../operations/performance.md#32-permissions).

??? faq "Semaphore loop speed"

    Benchmark semaphore performance:

    ```bash
    milk-semloopspeed
    ```

    Typical values: >100 kHz on modern hardware.

______________________________________________________________________

## 6. Getting Help

- **CLI help:** Type `@help` at the `milk-cli >` prompt
- **Command help:** `@help <module>.<command>` or `<module>.<command> -h` for detailed usage
- **Module list:** `@module list` to list all loaded modules
- **Documentation:** See [docs/index.md](../index.md)
- **Issues:** Report on [GitHub Issues](https://github.com/milk-org/milk/issues)

______________________________________________________________________

← [Documentation Index](../index.md)
