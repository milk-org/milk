---
tags:
  - processinfo
  - telemetry
  - profiling
---

# Process Info (`procinfo`)

The `procinfo` (Process Information) system is a critical telemetry and heartbeat monitoring layer
within `milk`. It works symbiotically with the Function Processing System (FPS) to ensure health
checks, profiling, and state visibility across the entire execution environment.

See also: [FPS](fps.md) · [Streams](streams.md) · [Programmer's Guide](../arch/programmers_guide.md)

## 1. Design and Purpose

Instead of blindly assuming processes are running simply because their process IDs exist, `procinfo`
maintains active heartbeats and state markers in shared memory. This is particularly crucial for
real-time control applications (like Adaptive Optics) where a process might "hang" mathematically
without crashing the executable.

## 2. The Output: `milk-procinfo-list`

The primary user-facing tool for this system is the `milk-procinfo-list` command. This tool scans
the system and provides a visual overview of all processes that have registered themselves with
`procinfo`.

### 2.1. State Tracking

A correctly implemented compute unit will constantly update its state so tools like
`milk-procinfo-list` can display:

- **IDLE / WAITING:** The loop is paused or blocking on a stream semaphore waiting for new data.
- **ACTIVE / RUNNING:** The compute loop is actively processing data. PIDs are highlighted green to
  indicate healthy processing.
- **FAILURE / ERROR:** If processing errors occur or the heartbeat stops, monitoring tools can flag
  the process for restart.

## 3. Loop Profiling

Along with boolean states, `procinfo` actively measures loop execution frequencies. It can display
the **Hz** (loops per second) for active pipelines. This means performance drops or bottlenecks in
stream processing are immediately visible from the top-level dashboard.

## 4. Standalone Executable Integration (`fpsexec`)

For `MILK_RUNNABLE` units run as an fpsexec (see [Programmer's Guide](../arch/programmers_guide.md)),
`procinfo` is automatically enabled and registered for you. Your executable simply needs to
correctly execute its while loop, and the framework pulses the heartbeat for you.

## 5. C Code Template

For custom usage without a `MILK_RUNNABLE` unit, here is how you initialize and use `PROCESSINFO`:

```c
#include <stdio.h>

#include "libmilkcommon/milkDebugTools.h" // RETURN_SUCCESS, RETURN_FAILURE
#include "libprocessinfo/processtools.h"

int functiontemplate_usingprocessinfo() {

    PROCESSINFO *processinfo;
    char pinfoname[STRINGMAXLEN_PROCESSINFO_NAME];
    sprintf(pinfoname, "aol%ld-acqRM", loopindex);

    char pinfodescr[STRINGMAXLEN_PROCESSINFO_DESCRIPTION];
    sprintf(pinfodescr, "NBcycle=%ld", NBcycle);

    char pinfomsg[STRINGMAXLEN_PROCESSINFO_DESCRIPTION];
    sprintf(pinfomsg, "starting setup");

    processinfo = processinfo_setup(
        pinfoname,	         // short name for the processinfo instance
        pinfodescr,    // description
        pinfomsg,  // message on startup
        __FUNCTION__, __FILE__, __LINE__
        );

	// OPTIONAL SETTINGS
    processinfo->MeasureTiming = 1; // Measure timing
    processinfo->loopcntMax = 100;  // -1 if infinite loop

    // =============================================
    // OPTIONAL: TESTING CONDITION FOR LOOP ENTRY
    // =============================================
    int loopOK = 1;
    if(0 /* error condition */) {
        processinfo_error(processinfo, "ERROR: no WFS reference");
        return RETURN_FAILURE;
    }

    // ==================================
    // STARTING LOOP
    // ==================================
    processinfo_loopstart(processinfo); // Notify processinfo that we are entering loop

    while(loopOK==1) {
	    loopOK = processinfo_loopstep(processinfo);

        // Semaphore wait goes here

        processinfo_exec_start(processinfo);
        if(processinfo_compute_status(processinfo)==1) {
            // computation ....
        }

        // Post semaphore(s) and counter(s)
        // process signals, increment loop counter
        processinfo_exec_end(processinfo);

        // OPTIONAL: MESSAGE WHILE LOOP RUNNING
        processinfo_WriteMessage(processinfo, "loop running fine");
    }

    // ==================================
    // ENDING LOOP
    // ==================================
    processinfo_cleanExit(processinfo);

    return RETURN_SUCCESS;
}
```

## 6. Important PROCESSINFO Struct Fields

Beyond the fields set automatically by the framework, these commonly-used fields can be configured
by the developer:

| Field               | Type        | Description                                                                                                |
| ------------------- | ----------- | ---------------------------------------------------------------------------------------------------------- |
| `name`              | `char[80]`  | Short process name (no spaces, no dots)                                                                    |
| `description`       | `char[200]` | Human-readable description string                                                                          |
| `unitname`          | `char[100]` | Unit the process runs (`MILK_UNIT_NAME`)                                                                   |
| `MeasureTiming`     | `int`       | Enable loop timing measurement                                                                             |
| `RT_priority`       | `int`       | RT priority 0–99, display only: applied at process start from `.procinfo.RTprio` (FPS) or `..RTprio` (CLI) |
| `loopcntMax`        | `int64_t`   | Max loop iterations (−1 = infinite)                                                                        |
| `CPUmask`           | `cpu_set_t` | CPU affinity mask for core pinning                                                                         |
| `triggermode`       | `int`       | Trigger type (semaphore, cnt, delay, on-clock, predict)                                                    |
| `triggerstreamname` | `char[80]`  | Name of input trigger stream                                                                               |
| `triggersem`        | `int`       | Semaphore index for trigger                                                                                |

## 7. Compute Function Macros

For `MILK_RUNNABLE` compute units, `milk_runnable.h` provides macros that wrap the `processinfo` API
for a standard compute loop; `self` is the `const MILK_RUNNABLE *` argument of the compute function:

| Macro                           | Purpose                                                  |
| ------------------------------- | -------------------------------------------------------- |
| `MILK_PROCINFO_INIT(self)`      | Allocate and register PROCESSINFO, set up signal handler |
| `MILK_PROCINFO_LOOPSTART(self)` | Start the compute loop (opens the loop body), set loopOK |
| `MILK_PROCINFO_END(self)`       | Per-iteration end (timing, counters), closes the loop    |

```c
static errno_t my_compute(const MILK_RUNNABLE *self)
{
    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)

    // ... per-iteration computation ...
    processinfo_update_output_stream(processinfo, imgout.im, imgin.im);

    MILK_PROCINFO_END(self)
    return RETURN_SUCCESS;
}
```

### Output Stream Updates

After writing to an output stream, call:

```c
processinfo_update_output_stream(processinfo, img.im, NULL);
```

Pass the triggering input `IMAGE *` as the third argument (or `NULL` if there is no upstream
trigger stream) to propagate stream process trace ancestry. This posts semaphores, increments
`cnt0`/`cnt1`, clears the `write` flag, and updates timing metadata. Always set
`img.im->md->write = 1` before modifying pixels.

### Input Stream Triggers

To wait on an input stream:

```c
processinfo_waitoninputstream_init(
    processinfo, imgin.im, PROCESSINFO_TRIGGERMODE_SEMAPHORE, -1);
// ... inside loop:
processinfo_waitoninputstream(processinfo);
```

Trigger modes (`PROCESSINFO_TRIGGERMODE_*`, FPS parameter `.procinfo.triggermode`):

| Value | Constant                  | Waits for                                                          |
| ----- | ------------------------- | ------------------------------------------------------------------ |
| 0     | `IMMEDIATE`               | nothing                                                            |
| 1     | `CNT0`                    | `cnt0` to change (busy-wait)                                       |
| 2     | `CNT1`                    | `cnt1` to change (busy-wait)                                       |
| 3     | `SEMAPHORE`               | a semaphore post, up to `triggertimeout`                           |
| 4     | `DELAY`                   | fixed-period sleep of `triggerdelay`                               |
| 5     | `SEMAPHORE_PROP_TIMEOUTS` | as `SEMAPHORE`, but the loop body also runs on timeout             |
| 6     | `CNT2`                    | `cnt0 < cnt2` (downstream flow control)                            |
| 7     | `ON_CLOCK`                | the next tick of a fixed grid of period `triggerdelay`             |
| 8     | `SEMAPHORE_PREDICT`       | as `SEMAPHORE`, with lower wake-up latency on a steady-rate stream |

`ON_CLOCK` anchors the grid on the previous tick, so a change of `triggerdelay` applies from
the last tick. Ticks already passed when the wait starts are skipped and counted in
`triggermissedframe`. It sleeps until 100 µs before the tick, then spins on the clock.
A period of 0 triggers immediately (busy loop). The clock is `CLOCK_MILK`: a system time step
causes one long wait or a burst of missed ticks.

`SEMAPHORE_PREDICT` estimates the stream's frame period, sleeps until 50 µs before the
predicted frame, spins on the semaphore for up to 200 µs, then falls back to a plain wait
until `triggertimeout`. The estimate restarts when the rate changes by more than 2×.

A timeout or signal skips the loop body, except with `SEMAPHORE_PROP_TIMEOUTS`.
The trigger mode is set at setup: changing `.procinfo.triggermode` while the loop runs is
not supported.

### Merging triggers

A unit has one trigger stream. To trigger on several, run `trigmerge`: it waits on up to 16
input streams and writes a small output stream each time its condition is met, and the unit
triggers on that output.

```bash
milk-fpsexec-mem-trigmerge -n dmtrig fpsinit dmch0 dmch1 dmtrig   # .in0 .in1 .out
@set f.dmtrig.in2=dmch2                                            # .in2 … .in15
milk-fpsexec-mem-trigmerge -n dmtrig -loops runstart               # -loopd SEC caps the rate
```

- `.logic` is `any` (fire when any input posts) or `all` (fire once every input has a new
  frame since the last fire). Inputs, `.logic` and `.timeout` can change while it runs.
- `.timeout` (seconds, 0 = never) fires anyway when no merge happened for that long.
- With `-loopd SEC` it fires at most once per period: inputs that arrive in between are merged
  into the next fire. Without it, it fires as soon as the condition is met.
- Clients that fall behind skip frames, as with any trigger: `trigmerge` does not wait for them.

The output is an int64 stream of 52 elements (N = 16 inputs, bit or index k = `.in<k>`):

| Elements      | Content                                                         |
| ------------- | --------------------------------------------------------------- |
| 0             | inputs that fired since the last fire (bitmask)                 |
| 1             | configured inputs (bitmask)                                     |
| 2             | inputs missing or, on a timeout, not received (bitmask)         |
| 3             | why it fired: 0 = condition met, 1 = timeout                    |
| 4 … 19        | each input's `cnt0` when it fired                               |
| 20 … 35       | how many frames each input moved since the last fire            |
| 36 … 51       | each input's write time, in ns                                  |

The output's own `cnt0` and write time record the fire itself.

---

← [Documentation Index](../index.md)
