---
tags:
  - streams
  - imagestreamio
  - zero-copy
  - shared-memory
---

# Shared Memory Streams (`ImageStreamIO`)

`milk` is built around a low-latency, zero-copy architecture designed for high-performance
pipelines. This core feature is powered by `ImageStreamIO` which allocates streams (n-dimensional
tensors, typically images or data cubes) directly in a tmpfs directory (`$MILK_SHM_DIR`, by default
`/milk/shm`).

See also: [FPS](fps.md) · [Process Info](procinfo.md) · [CLI Reference](CLIcore.md) ·
[Scripts Reference](scripts.md) · [pyMilk](pyMilk.md)

## 1. Core Concepts

Unlike file-system-based intermediate data passing, `ImageStreamIO` provides direct memory pointers
to running compute units. Processes can read from or write to the same stream with microsecond
latencies.

```mermaid
sequenceDiagram
    participant Writer as Compute Unit A (Writer)
    participant SHM as MILK_SHM_DIR (ImageStreamIO)
    participant Reader as Compute Unit B (Reader)

    Note over Writer, Reader: Zero-copy shared memory architecture
    Writer->>SHM: imgid_mkimage("stream1")
    Reader->>SHM: imgid_connect()
    Reader->>Reader: Wait for Semaphore

    loop Frame processing
        Writer->>Writer: Compute new frame
        Writer->>SHM: Write direct memory pointer
        Writer->>SHM: Post Semaphore
        SHM-->>Reader: Wakeup Signal
        Reader->>SHM: Read direct memory pointer
    end
```

## 2. Metadata and Semaphores

Every stream contains more than just pixel values. It includes a comprehensive metadata header:

1. **Dimensionality:** Size and shape axes (1D arrays to 3D cubes).
2. **Data Types:** Support for signed/unsigned integers and floating point up to 64-bit precision.
3. **Keywords:** An embedded dictionary of FITS-style keywords to propagate state (e.g., exposure
   parameters or telemetry data).
4. **Semaphores:** POSIX semaphores are bound natively to streams. When a compute unit finishes
   writing a frame, it posts a semaphore. Downstream processes blocking on that stream immediately
   wake up, ensuring synchronized cascading pipelines.

## 3. Stream Modifiers

When interacting with streams on the CLI or within `milk` algorithms, standard modifiers are
supported directly inside the stream string, as a prefix: e.g. passing `@L:myImage` to a module.
`@help streams` lists them, and TAB completes them.

- `@S:` (Shared): Expected to reside in `$MILK_SHM_DIR`. This is the default if no modifier is given.
- `@L:` (Local): Allocated in private local process memory. Used for internal buffering that doesn't
  need to be visible externally.
- `@E:` (Exists): The stream must already exist. Returns an error if not found.
- `@N:` (New): The stream must **not** exist. Returns an error if it already exists.
- `@F:` (FITS): Load the image from `./conf/shmim.<name>.fits`.
- `@T<type>:`: Set creation data type (e.g., `@TF32:im1`, `@TU16:im2`, `@TC64:im3`).

Entity-path prefixes are also recognized in stream names: `s.im1` or `stream.im1` selects shared
memory (`@S:`), while `l.im1` or `local.im1` selects local process memory (`@L:`).

> [!NOTE]
> FITS configuration files (`./conf/shmim.<name>.fits`) are checked automatically in the default
> search order when connecting to a stream. No explicit modifier is needed. `iofits.loadfits`
> (`milk-fpsexec-iofits-loadfits` and `milk-FITS2shm`) natively loads uncompressed `.fits`, gzip
> `.fits.gz`, and Rice tile-compressed `.fits.fz` images and cubes.

Modifiers are composable: `@LE:name` means "local memory, must exist", and `@STF32:im1` means
"shared memory, float32".

_When writing modules using `fpsexec` patterns, passing a non-existent or disallowed modifier
automatically alerts the user and aborts the module spin-up to prevent silent failures._

### `@T<type>:` Type Modifier

The `@T<type>:` modifier embeds creation type hints directly in the stream name string:

| Modifier  | Example      | Data Type          |
| --------- | ------------ | ------------------ |
| `@TU8:`   | `@TU8:im1`   | `uint8`            |
| `@TI8:`   | `@TI8:im1`   | `int8`             |
| `@TU16:`  | `@TU16:im1`  | `uint16`           |
| `@TI16:`  | `@TI16:im1`  | `int16`            |
| `@TU32:`  | `@TU32:im1`  | `uint32`           |
| `@TI32:`  | `@TI32:im1`  | `int32`            |
| `@TU64:`  | `@TU64:im1`  | `uint64`           |
| `@TI64:`  | `@TI64:im1`  | `int64`            |
| `@TF16:`  | `@TF16:im1`  | `float16` (half)   |
| `@TF32:`  | `@TF32:im1`  | `float32`          |
| `@TF64:`  | `@TF64:im1`  | `float64` (double) |
| `@TC64:`  | `@TC64:im1`  | `complex_float`    |
| `@TC128:` | `@TC128:im1` | `complex_double`   |

`@TUI8:` … `@TUI64:` and `@TSI8:` … `@TSI64:` are read as the unsigned and signed types too.

> [!NOTE]
> The legacy `t<type>>` prefix syntax (e.g., `tf32>im1`) is deprecated; use `@T<type>:im1` instead.

These are parsed by `imgid_make_from_name()`. Keyword count and circular buffer size are set via
`mdt->NBkw` and `mdt->CBsize` before the image is created ([§5](#5-c-api-imgid)). Shared memory is the
default; use `@S:` for explicit shared-memory annotation if needed.

## 4. Introspection and CLI Tools

Tools like `milk-streamCTRL` provide real-time introspection into active streams, displaying frame
arrival rates, recent values, and the current state of semaphores without disrupting operations.
To look at 2D or 3D stream pixels in the terminal, use [`milk-termview`](termview.md).

Standalone C utilities manage and synchronize shared-memory streams from outside a session:

| Tool                                   | Purpose                                                                                                             |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `milk-stream-list`, `milk-stream-info` | List active streams or inspect a stream's metadata, readers/writers, and lineage                                    |
| `milk-stream-create`, `milk-stream-rm` | Create streams, or remove streams (`-r` regex, `--ignore-missing`, multi-target)                                    |
| `milk-stream-link`                     | Create or atomically swap `.im.shm` symlinks (`-s <src> <link>`, `<src>=<link>...`, `-b <file\|->`)                 |
| `milk-stream-wait`                     | Block via `inotify` and semaphores until `<stream>[:WxH[xD]][+N]` exists, matches geometry, and advances `N` frames |

## 5. C API (`IMGID`)

`milk` uses the `IMGID` structure to hold references to images and streams. This structure is one
level above `ImageStreamIO`, and is local to the `milk` process. It is the preferred way to pass
images and streams as function arguments.

=== "Create"

    Creating a blank `IMGID` (does not allocate memory yet):

    ```c
    static inline IMGID imgid_make()
    ```

    Creating an `IMGID` with a name:

    ```c
    static inline IMGID imgid_make_from_name(
        CONST_WORD name
    )
    ```

    Creating a new stream in shared memory, in milk's image table:

    ```c
    IMGID img = imgid_make_from_name("im1");
    img.mdt->naxis = 2;
    img.mdt->size[0] = 128;
    img.mdt->size[1] = 128;
    img.mdt->shared = 1; // 1 = SHM, 0 = local

    imgid_create_registered(&img);
    ```

    Three functions create the image an `IMGID`'s template (`mdt`) describes:

    | Function                        | In the image table | Use                                                                                                                                        |
    | ------------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
    | `imgid_create_registered(&img)` | yes                | module code; a compatible image of the same name is reused and cleared                                                                     |
    | `imcreateIMGID(&img)`           | yes                | the same, but nothing happens if `img` already resolved to an image, and a reused image keeps its pixels                                   |
    | `imgid_mkimage(&img)`           | no                 | an owner that keeps the image to itself, or engine code without the table: allocate `img.im` first; `RegisterIMGID()` adds it to the table |

    Other commands find an image by name only if it is in the table.

=== "Connect"

    Connect to an existing stream:

    ```c
    IMGID img1 = imgid_make_from_name("streamname1");
    imgid_connect(&img1, IMGID_CONNECT_NOCHECK);
    if (img1.ID == -1) {
        // handle failure
    }
    ```

    Type modifiers like `@TF32:im1` set the data type automatically. Use `@S:` / `@L:` modifiers for
    location control (see section 3 above).

=== "Format-checked"

    Ensure the stream has specific dimensions, or create it if it doesn't match:

    ```c
    IMGID img1 = imgid_make_from_name("streamname1");
    img1.mdt->naxis = 2;
    img1.mdt->size[0] = 128;
    img1.mdt->size[1] = 128;

    // Create if format is wrong or doesn't exist
    imgid_connect(&img1,
        IMGID_CONNECT_CHECK_CREATE);
    ```

    Typed convenience function:

    ```c
    // Force 2D float32 creation/connection
    IMGID img1 = imgid_make_from_name("streamname1");
    imgid_connect_create_2Df32(
        &img1, xsize, ysize
    );
    ```

<!-- prettier-ignore -->

!!! tip

    Functions should prefer passing parameters using `IMGID` pointers and accessing pixels through
    `img.im->array.F` or similar data type unions based on `img.im->md->datatype`.

## 6. Stream Process Trace (Ancestry)

Every stream carries an array of `STREAM_PROC_TRACE` entries (`IMAGE_NB_PROCTRACE` = 10 by default)
that records which processes produced the data and which upstream streams triggered them.

### Data Structure

Each entry contains:

| Field             | Type              | Description                                    |
| ----------------- | ----------------- | ---------------------------------------------- |
| `procwrite_PID`   | `pid_t`           | PID of writing process                         |
| `trigger_inode`   | `ino_t`           | inode of triggering stream                     |
| `trigsemindex`    | `int`             | Trigger semaphore index                        |
| `triggermode`     | `int`             | How process was triggered (sem, cnt0, delay)   |
| `triggerstatus`   | `int`             | Trigger result (waiting, received, timed out)  |
| `ts_procstart`    | `struct timespec` | When process computation started               |
| `ts_streamupdate` | `struct timespec` | When stream was written                        |
| `cnt0`            | `uint64_t`        | Trigger stream's frame counter at trigger time |

### How It Works

When a compute unit calls
`processinfo_update_output_stream(processinfo, output_image, input_image)`:

1. The function writes the current process's info into `output_image->streamproctrace[0]`.
2. It copies `input_image->streamproctrace[0..N-2]` into `output_image->streamproctrace[1..N-1]`,
   preserving the upstream ancestry chain.
3. It then calls `ImageStreamIO_UpdateIm()` to finalize.

This creates a rolling history where `[0]` is always the most recent writer and `[N-1]` is the
oldest ancestor in the chain.

### Viewing the Trace

- In `milk-CTRL` (or `milk-streamCTRL`), F3: select a stream, press Right to open the inspector and
  Right again until the TRACE page: each hop's process, trigger stream, mode and timing.
- In `milk-CTRL` overview: the trace is used to draw stream→process→stream dependency graphs.

______________________________________________________________________

← [Documentation Index](../index.md)
