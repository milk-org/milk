// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo.h
 * @brief Processinfo module
 */

/**
 * @file    processinfo.h
 *
 *
 *
 */

#ifndef _PROCESSINFO_H
#define _PROCESSINFO_H

#include <time.h>
#include <sys/types.h>
#include <stdint.h>
#include <sched.h> // for cpu_set_t

#include "ImageStreamIO/ImageStruct.h"

typedef long imageID;

#define STRINGMAXLEN_PROCESSINFO_NAME 80
#define STRINGMAXLEN_PROCESSINFO_SRCFUNC 200
#define STRINGMAXLEN_PROCESSINFO_SRCFILE 200
#define STRINGMAXLEN_PROCESSINFO_TMUXNAME 100
#define STRINGMAXLEN_PROCESSINFO_STATUSMSG 200
#define STRINGMAXLEN_PROCESSINFO_LOGFILENAME 250
#define STRINGMAXLEN_PROCESSINFO_DESCRIPTION 200

// timing info for real-time loop processes
#define PROCESSINFO_NBtimer 100


#define PROCESSINFO_CTRLVAL_RUN 0
#define PROCESSINFO_CTRLVAL_PAUSE 1
#define PROCESSINFO_CTRLVAL_INCR 2
#define PROCESSINFO_CTRLVAL_EXIT 3

#define PROCESSINFO_LOOPSTAT_INIT 0
#define PROCESSINFO_LOOPSTAT_ACTIVE 1
#define PROCESSINFO_LOOPSTAT_PAUSE 2
#define PROCESSINFO_LOOPSTAT_STOP 3
#define PROCESSINFO_LOOPSTAT_ERROR 4
#define PROCESSINFO_LOOPSTAT_SPIN 5
#define PROCESSINFO_LOOPSTAT_CRASHED 6

#define PROCESSINFOLISTSIZE 50000

// uncomment to enable LOGFILE for debugging
//#define PROCESSINFO_LOGFILE

//
// This structure maintains a list of active processes
// It is used to quickly build (without scanning directory) an array of
// PROCESSINFO
//
typedef struct
{
    char   version[32]; // structure version, validated by processinfo_shm_link()
    pid_t  PIDarray[PROCESSINFOLISTSIZE];
    int    active[PROCESSINFOLISTSIZE];
    char   pnamearray[PROCESSINFOLISTSIZE][STRINGMAXLEN_PROCESSINFO_NAME]; // short name
    double createtime[PROCESSINFOLISTSIZE];

    uint32_t doorbell __attribute__((aligned(64))); // futex "C": +1 per notification from any pinfo
    uint32_t waiters __attribute__((aligned(64)));  // number of doorbell waiters
} PROCESSINFOLIST;

extern PROCESSINFOLIST *pinfolist;

#ifndef MILK_NO_CLI
extern pid_t CLIPID;
#endif

/**
 *
 * This structure hold process information and hooks required for basic
 * monitoring and control Unlike the larger DATA structure above, it is meant to
 * be stored in shared memory for fast access by other processes
 *
 *
 * File name:  /tmp/proc.PID.shm
 *
 */
typedef struct PROCESSINFO
{
    char version[32]; /// structure version, must equal MILK_PROCESSINFO_VERSION

    char name[STRINGMAXLEN_PROCESSINFO_NAME]; /// process name (human-readable)

    char source_FUNCTION[STRINGMAXLEN_PROCESSINFO_SRCFUNC]; /// source code function
    char source_FILE[STRINGMAXLEN_PROCESSINFO_SRCFILE];     /// source code file
    int  source_LINE;                                       /// source code line

    pid_t PID; /// process ID; file name is /tmp/proc.PID.shm

    struct timespec createtime; // time at which pinfo was created

    long loopcnt;    // counter, useful for loop processes to monitor activity
    long loopcntMax; // exit loop if loopcnt = loopcntMax. Set to -1 for infinite loop
    int  CTRLval;    // control value to be externally written.
    // 0: run                     (default)
    // 1: pause
    // 2: increment single step (will go back to 1)
    // 3: exit loop

    char tmuxname[STRINGMAXLEN_PROCESSINFO_TMUXNAME];
    // name of tmux session in which process is running, or
    // "NULL"

    int loopstat;
    // 0: INIT       Initialization before loop
    // 1: ACTIVE     in loop
    // 2: PAUSED     loop paused (do not iterate)
    // 3: STOPPED    terminated (clean exit following user request to stop process)
    // 4: ERROR      process could not run, typically used when loop can't start, e.g. missing input
    // 5: SPINNING   do not compute (loop iterates, but does not compute. output stream(s) will still be posted/incremented)
    // 6: CRASHED    pid has gone away without proper exit sequence. Will attempt to generate exit log file (using atexit) to identify crash location

    char statusmsg[STRINGMAXLEN_PROCESSINFO_STATUSMSG]; // status message
    int  statuscode;                                    // status code

#ifdef PROCESSINFO_LOGFILE
    FILE *logFile;
    char  logfilename[STRINGMAXLEN_PROCESSINFO_LOGFILENAME];
#endif

    // OPTIONAL INPUT STREAM SETUP
    // Used to specify which stream will trigger the computation and track trigger state
    // Enables use of function processinfo_waitoninputstream()
    // Enables streamproctrace entry
    // Must be inialized by processinfo_waitoninputstream_init()
    int             triggermode;     // see TRIGGERMODE codes
    imageID         triggerstreamID; // -1 if not initialized
    ino_t           triggerstreaminode;
    char            triggerstreamname[STRINGMAXLEN_IMAGE_NAME];
    int             triggersem;       // semaphore index
    uint64_t        triggerstreamcnt; // previous value of trigger counter, updates on trigger
    struct timespec triggerdelay;     // for PROCESSINFO_TRIGGERMODE_DELAY
    struct timespec triggertimeout;   // how long to wait until trigger ?
    uint64_t        trigggertimeoutcnt;
    int             triggermissedframe; // have we missed any frame, if yes how many ?
    //  0  : no missed frame, loop has been waiting for semaphore to be posted
    //  1  : no missed frame, but semaphore was already posted and at 1 when triggering
    //  2+ : frame(s) missed
    uint64_t triggermissedframe_cumul; // cumulative missed frames
    int      triggerstatus;            // see TRIGGERSTATUS codes
    // ON_CLOCK: grid time of last tick; SEM_PREDICT: last sem arrival (0 = unset)
    int64_t trigger_t0_ns;
    // SEM_PREDICT: estimated inter-arrival period (0 = unknown)
    int64_t trigger_period_ns;

    // Pointer to trigger image (process-local, not valid in SHM for other processes)
    // Used by libprocessinfo to wait on stream without depending on global data
    IMAGE *trigger_image;

    int       RT_priority; // -1 if unused. 0-99 for higher priority
    cpu_set_t CPUmask;

    // OPTIONAL TIMING MEASUREMENT
    // Used to measure how long loop process takes to complete task
    // Provides means to stop/pause loop process if timing constraints exceeded
    //
    int MeasureTiming; // 1 if timing is measured, 0 otherwise

    // the last PROCESSINFO_NBtimer times are stored in a circular buffer, from
    // which timing stats are derived
    int             timerindex;      // last written index in circular buffer
    uint64_t        timingbuffercnt; // increments every cycle of the circular buffer
    struct timespec texecstart[PROCESSINFO_NBtimer]; // task starts
    struct timespec texecend[PROCESSINFO_NBtimer];   // task ends
    struct timespec ttrigger[PROCESSINFO_NBtimer];   // trigger time (image writetime), 0 = n/a

    // telemetry notification (futex "A"), updated every PROCESSINFO_NBtimer/2 entries in exec_end
    uint32_t tlm_futex __attribute__((aligned(64))); // +1 per notification; seqlock for snapshot
    uint32_t tlm_waiters;                            // number of waiters (consumer inc/dec)
    int      tlm_snap_timerindex;                    // timerindex at notification
    uint64_t tlm_snap_bufcnt;                        // timingbuffercnt at notification

    long dtmedian_iter_ns; // median time offset between iterations [nanosec]
    long dtmedian_exec_ns; // median compute/busy time [nanosec]

    // If enabled=1, pause process if dtiter larger than limit
    int  dtiter_limit_enable;
    long dtiter_limit_value;
    long dtiter_limit_cnt;

    // If enabled=1, pause process if dtexec larger than limit
    int  dtexec_limit_enable;
    long dtexec_limit_value;
    long dtexec_limit_cnt;

    char description[STRINGMAXLEN_PROCESSINFO_DESCRIPTION];

} PROCESSINFO;

#endif
