// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processtools_trigger.c
 *
 *
 */


#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <time.h>

#include "processinfo_internal.h"
#include "processinfo_signals.h"
#include "processinfo_WriteMessage.h"
#include "processtools_trigger.h"
#include "ImageStreamIO/ImageStreamIO.h"


// SEMAPHORE_PREDICT: wake this long before the predicted frame, then spin this long at most
#define TRIG_PREDICT_MARGIN_NS 50000
#define TRIG_PREDICT_SPIN_NS 200000

/** @brief Return 1 if the trigger mode is driven by a trigger image (cnt or semaphore) */
int trig_mode_is_image_based(int triggermode)
{
    switch (triggermode)
    {
    case PROCESSINFO_TRIGGERMODE_CNT0:
    case PROCESSINFO_TRIGGERMODE_CNT1:
    case PROCESSINFO_TRIGGERMODE_CNT2:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PREDICT:
        return 1;
    default:
        return 0;
    }
}

/* Per-mode waiters: _trig_wait_<mode>(processinfo, image)
 *  pre:  processinfo->triggerstatus == PROCESSINFO_TRIGGERSTATUS_WAITING
 *        processinfo->triggermissedframe == 0
 *        image != NULL for stream-based modes (checked by the dispatcher)
 *  does: block until the trigger; may update triggerstreamcnt, triggermissedframe,
 *        trigggertimeoutcnt
 *  ret:  PROCESSINFO_TRIGGERSTATUS_RECEIVED or PROCESSINFO_TRIGGERSTATUS_TIMEDOUT
 *  must not touch triggerstatus or triggermissedframe_cumul: the dispatcher owns them */

/** @brief Wait for a counter (cnt0 or cnt1) to change; record missed frames */
static int _trig_wait_cnt(PROCESSINFO *processinfo, volatile uint64_t *cnt)
{
    while (*cnt == processinfo->triggerstreamcnt)
    {
        usleep(5);
    }
    processinfo->triggermissedframe = *cnt - processinfo->triggerstreamcnt - 1;
    processinfo->triggerstreamcnt   = *cnt;

    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

/** @brief Wait until cnt0 < cnt2 (allowed to proceed)
 *
 * Generally used as a reversed trigger: the trigger stream is the compute
 * unit's own output, and downstream increments cnt2 when it is ready to
 * ingest new data.
 */
static int _trig_wait_cnt2(PROCESSINFO *processinfo, IMAGE *image)
{
    while (image->md->cnt0 >= image->md->cnt2)
    {
        usleep(5);
    }
    processinfo->triggermissedframe = 0;
    processinfo->triggerstreamcnt   = image->md->cnt0;

    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

/** @brief Return at the next tick of a fixed period, on an absolute CLOCK_MONOTONIC deadline.
 *
 * Relative nanosleep drifts by the loop's own run time and, under the default 50 us timer slack,
 * cannot do periods below ~60 us. Sleeps in <= 20 ms slices so CTRLval=3 or a stop signal wakes
 * promptly without hanging.
 */
static int _trig_wait_delay(PROCESSINFO *processinfo)
{
    static struct timespec deadline;
    static int             armed     = 0;
    static int             slack_set = 0;
    const struct timespec  d         = processinfo->triggerdelay;
    struct timespec        now;

    clock_gettime(CLOCK_MONOTONIC, &now);
    if (!slack_set && d.tv_sec == 0 && d.tv_nsec < 1000000L)
    {
        (void) prctl(PR_SET_TIMERSLACK, 1000UL); /* 1 us: sub-millisecond periods are meant */
        slack_set = 1;
    }
    if (!armed)
    {
        deadline = now;
        armed    = 1;
    }
    deadline.tv_sec += d.tv_sec;
    deadline.tv_nsec += d.tv_nsec;
    if (deadline.tv_nsec >= 1000000000L)
    {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000L;
    }
    /* fell behind by more than one period (a long iteration, a pause): resume from now, no burst */
    int64_t late_ns = (int64_t) (now.tv_sec - deadline.tv_sec) * 1000000000LL +
                      (now.tv_nsec - deadline.tv_nsec);
    if (late_ns > (int64_t) d.tv_sec * 1000000000LL + d.tv_nsec)
    {
        deadline = now;
    }
    /* Wait toward deadline in <= 20 ms slices so CTRLval=EXIT or SIGINT/TERM wakes promptly */
    while (!processinfo_exit_requested(processinfo))
    {
        struct timespec cur;
        clock_gettime(CLOCK_MONOTONIC, &cur);
        int64_t rem_ns = (int64_t) (deadline.tv_sec - cur.tv_sec) * 1000000000LL +
                         (deadline.tv_nsec - cur.tv_nsec);
        if (rem_ns <= 0)
        {
            break;
        }
        struct timespec target = deadline;
        int             sliced = (rem_ns > 20000000LL);
        if (sliced)
        {
            target = cur;
            target.tv_nsec += 20000000L;
            if (target.tv_nsec >= 1000000000L)
            {
                target.tv_sec++;
                target.tv_nsec -= 1000000000L;
            }
        }
        int rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, NULL);
        if (rc == 0 && !sliced)
        {
            break;
        }
    }
    if (processinfo_exit_requested(processinfo))
    {
        return PROCESSINFO_TRIGGERSTATUS_TIMEDOUT;
    }
    processinfo->triggerstreamcnt++;

    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

// ON_CLOCK: nanosleep wakes this long before the tick, then busy-waits on the clock
#define TRIG_CLOCK_SPIN_NS 100000

/** @brief Wait for the next tick of a clock grid of period processinfo->triggerdelay
 *
 * The grid is anchored on the last tick (trigger_t0_ns), so a period change applies
 * from the last tick. Ticks already passed are skipped and counted as missed.
 */
static int _trig_wait_on_clock(PROCESSINFO *processinfo)
{
    int64_t         period = timespec_to_ns(processinfo->triggerdelay);
    struct timespec ts;

    clock_gettime(CLOCK_MILK, &ts);
    int64_t now = timespec_to_ns(ts);

    if (period <= 0)
    {
        processinfo->trigger_t0_ns = now;
        processinfo->triggerstreamcnt++;
        return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
    }

    if (processinfo->trigger_t0_ns == 0)
    {
        processinfo->trigger_t0_ns = now;
    }
    int64_t t0 = processinfo->trigger_t0_ns;

    // whole periods already passed since the last tick: skipped, no catch-up
    int64_t n        = (now >= t0 + period) ? (now - t0) / period : 0;
    int64_t t_target = t0 + (n + 1) * period;

    if (t_target - TRIG_CLOCK_SPIN_NS > now)
    {
        struct timespec twake = ns_to_timespec(t_target - TRIG_CLOCK_SPIN_NS);
        // clock_nanosleep returns the error number, it does not set errno
        if (clock_nanosleep(CLOCK_MILK, TIMER_ABSTIME, &twake, NULL) == EINTR)
        {
            // like the semaphore EINTR path: no iteration, not counted as a timeout
            return PROCESSINFO_TRIGGERSTATUS_TIMEDOUT;
        }
    }
    do
    {
        clock_gettime(CLOCK_MILK, &ts);
    } while (timespec_to_ns(ts) < t_target);

    processinfo->trigger_t0_ns      = t_target;
    processinfo->triggermissedframe = (int) n;
    processinfo->triggerstreamcnt += n + 1;

    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

/** @brief Drain the trigger semaphore; returns count of posts drained (missed = max(0, drained-1)) */
static int _trig_sem_drain(PROCESSINFO *processinfo, IMAGE *image)
{
    int drained = 0;
    int semr    = 0;
    while (semr == 0)
    {
        // this should only run once, returning semr = -1 with errno = EAGAIN
        // otherwise, we're potentially missing frames
        DEBUG_TRACEPOINT("sem_trywait");
        semr = ImageStreamIO_semtrywait(image, processinfo->triggersem);
        if (semr == 0)
        {
            drained++;
        }
    }
    processinfo->triggermissedframe = (drained > 0) ? (drained - 1) : 0;
    return drained;
}

static void trigger_timeout_recheck(PROCESSINFO *processinfo, IMAGE *image);

/** @brief Timed wait on the trigger semaphore until an absolute CLOCK_MILK deadline in ns
 *  @return 0 if the semaphore was taken, else errno (ETIMEDOUT, EINTR, ...) */
static int _trig_sem_timedwait_raw(PROCESSINFO *processinfo, IMAGE *image, int64_t deadline_ns)
{
    struct timespec ts = ns_to_timespec(deadline_ns);
    return (ImageStreamIO_semtimedwait(image, processinfo->triggersem, &ts) == -1) ? errno : 0;
}

/** @brief Map a _trig_sem_timedwait_raw result to a trigger status; count timeouts */
static int _trig_sem_status(PROCESSINFO *processinfo, IMAGE *image, int err)
{
    if (err == ETIMEDOUT)
    {
        processinfo->trigggertimeoutcnt++;
        trigger_timeout_recheck(processinfo, image);
        return PROCESSINFO_TRIGGERSTATUS_TIMEDOUT;
    }
    if (err == EINTR)
    {
        // interrupted by a signal: like a timeout, so no compute iteration runs,
        // but not counted as one. processinfo_loopstep() sees the stop signal.
        return PROCESSINFO_TRIGGERSTATUS_TIMEDOUT;
    }
    // Quirk (preserved): an errno other than ETIMEDOUT/EINTR leaves RECEIVED
    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

/** @brief Timed wait on the trigger semaphore until an absolute CLOCK_MILK deadline in ns */
static int _trig_sem_timedwait(PROCESSINFO *processinfo, IMAGE *image, int64_t deadline_ns)
{
    return _trig_sem_status(processinfo, image,
                            _trig_sem_timedwait_raw(processinfo, image, deadline_ns));
}

/** @brief Semaphore wait (SEMAPHORE and SEMAPHORE_PROP_TIMEOUTS): drain, then timed wait */
static int _trig_wait_semaphore(PROCESSINFO *processinfo, IMAGE *image)
{
    DEBUG_TRACEPOINT("wait on semaphore");

    struct timespec ts;
    if (clock_gettime(CLOCK_MILK, &ts) == -1)
    {
        PRINT_ERROR("clock_gettime: %s", strerror(errno));
        exit(EXIT_FAILURE);
    }

    DEBUG_TRACEPOINT("test sem status");
    int missed = _trig_sem_drain(processinfo, image);
    DEBUG_TRACEPOINT("triggermissedframe = %d", processinfo->triggermissedframe);
    if (missed != 0)
    {
        return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
    }

    DEBUG_TRACEPOINT("timedwait");
    return _trig_sem_timedwait(processinfo, image,
                               timespec_to_ns(ts) + timespec_to_ns(processinfo->triggertimeout));
}

/** @brief Current CLOCK_MILK time in ns */
static int64_t _trig_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MILK, &ts);
    return timespec_to_ns(ts);
}

/** @brief Semaphore wait that predicts the next frame from the inter-arrival period
 *
 * trigger_t0_ns is the last arrival, trigger_period_ns the estimated period (EMA).
 * Sleep on the semaphore until TRIG_PREDICT_MARGIN_NS before the predicted arrival,
 * spin on trywait for up to TRIG_PREDICT_SPIN_NS, then fall back to a timed wait
 * until the trigger timeout.
 */
static int _trig_wait_sem_predict(PROCESSINFO *processinfo, IMAGE *image)
{
    int64_t now       = _trig_now_ns();
    int64_t deadline  = now + timespec_to_ns(processinfo->triggertimeout);
    int64_t t0        = processinfo->trigger_t0_ns;
    int64_t period    = processinfo->trigger_period_ns;
    int     status    = PROCESSINFO_TRIGGERSTATUS_RECEIVED;
    int     wait_done = 0; // set once the wait has a final result (received or timed out)

    // 1. frame(s) already posted: arrival time unknown, so do not update the period
    if (_trig_sem_drain(processinfo, image) != 0)
    {
        processinfo->trigger_t0_ns = now;
        return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
    }

    // 2-3. sleep until shortly before the predicted arrival
    if (t0 != 0 && period != 0 && t0 + period - TRIG_PREDICT_MARGIN_NS > now)
    {
        int64_t twake = t0 + period - TRIG_PREDICT_MARGIN_NS;
        int err = _trig_sem_timedwait_raw(processinfo, image, twake < deadline ? twake : deadline);
        if (err != ETIMEDOUT || twake >= deadline)
        {
            status    = _trig_sem_status(processinfo, image, err);
            wait_done = 1;
        }
    }

    // 4. spin around the predicted arrival
    if (!wait_done)
    {
        int64_t tspin = _trig_now_ns() + TRIG_PREDICT_SPIN_NS;
        if (tspin > deadline)
        {
            tspin = deadline;
        }
        do
        {
            if (ImageStreamIO_semtrywait(image, processinfo->triggersem) == 0)
            {
                wait_done = 1;
                break;
            }
        } while (_trig_now_ns() < tspin);
    }

    // 5. fall back to a timed wait until the trigger timeout
    if (!wait_done)
    {
        status = _trig_sem_timedwait(processinfo, image, deadline);
    }

    if (status == PROCESSINFO_TRIGGERSTATUS_RECEIVED)
    {
        now        = _trig_now_ns();
        int64_t dt = now - t0;
        if (t0 == 0 || dt <= 0)
        {
            // no previous arrival: keep the estimate
        }
        else if (period == 0 || 2 * dt < period || dt > 2 * period)
        {
            // no estimate, or rate change: restart from this interval
            processinfo->trigger_period_ns = dt;
        }
        else
        {
            // EMA, alpha = 1/8
            processinfo->trigger_period_ns = period + (dt - period) / 8;
        }
        processinfo->trigger_t0_ns = now;
    }
    else
    {
        processinfo->trigger_t0_ns     = 0;
        processinfo->trigger_period_ns = 0;
    }
    return status;
}

/**
 * trigger_timeout_recheck - After a semaphore timeout: remap a re-created trigger stream, report a dead owner
 * @processinfo: Process info whose trigger timed out
 * @image:       The trigger stream's IMAGE (the runtime's slot, remapped in place)
 *
 * A stream re-created by its owner has a new inode: the old mapping never sees a frame again, so it is
 * reopened in the same IMAGE and the semaphore slot re-picked. An owner that is gone is reported once
 * through the processinfo message, instead of silent 2 s timeouts forever.
 */
static void trigger_timeout_recheck(PROCESSINFO *processinfo, IMAGE *image)
{
    static pid_t reported_owner = 0;
    char         fname[1024];
    struct stat  st;

    if (image == NULL || image->md == NULL)
    {
        return;
    }
    if (ImageStreamIO_filename(fname, sizeof(fname), processinfo->triggerstreamname) ==
            IMAGESTREAMIO_SUCCESS &&
        stat(fname, &st) == 0 && st.st_ino != processinfo->triggerstreaminode)
    {
        IMAGE tmp;
        memset(&tmp, 0, sizeof(tmp));
        /* the same call the calculator's refresh uses: the slot stays a used, named table entry */
        if (ImageStreamIO_read_sharedmem_image_toIMAGE(processinfo->triggerstreamname, &tmp) ==
                IMAGESTREAMIO_SUCCESS &&
            tmp.md != NULL)
        {
            ImageStreamIO_closeIm(image);
            *image                          = tmp;
            image->used                     = 1;
            processinfo->triggerstreaminode = image->md[0].inode;
            processinfo->triggerstreamcnt   = image->md[0].cnt0;
            processinfo->triggersem         = ImageStreamIO_getsemwaitindex(image, -1);
            reported_owner                  = 0;
            processinfo_WriteMessage(processinfo, "trigger stream re-created: remapped");
        }
        return;
    }
    pid_t owner = image->md[0].ownerPID;
    if (owner > 0 && owner != reported_owner && kill(owner, 0) == -1 && errno == ESRCH)
    {
        char msg[200];
        snprintf(msg, sizeof(msg), "trigger %s: owner %d gone", processinfo->triggerstreamname,
                 (int) owner);
        processinfo_WriteMessage(processinfo, msg);
        reported_owner = owner;
    }
}

/** @brief Set up input wait stream
 *
 * Specify stream on which the loop process will be triggering, and
 * what is the trigger mode.
 *
 * The actual trigger mode may be different from the requested trigger mode.
 *
 * The standard option should be tiggermode = PROCESSINFO_TRIGGERMODE_SEMAPHORE
 * and semindex = -1, which will automatically find a suitable semaphore
 *
 */
errno_t processinfo_waitoninputstream_init(PROCESSINFO *processinfo,
                                           IMAGE       *image,
                                           int          triggermode,
                                           int          semindexrequested)
{
    DEBUG_TRACE_FSTART("%p %d %d", (void *) image, triggermode, semindexrequested);

    // Legacy support: triggerstreamID is not used internally by the library anymore
    // but we can set it to -1 to indicate unused.
    processinfo->triggerstreamID = -1;
    processinfo->trigger_image   = image;

    if (image != NULL)
    {
        processinfo->triggerstreaminode = image->md->inode;
        strncpy(processinfo->triggerstreamname, image->md->name, STRINGMAXLEN_IMAGE_NAME);
    }
    else
    {
        // convention : stream name single space : inactive
        DEBUG_TRACEPOINT("Setting trigger stream name to single space");
        processinfo->triggerstreaminode = 0;
        strncpy(processinfo->triggerstreamname, " ", STRINGMAXLEN_IMAGE_NAME - 1);
        processinfo->triggerstreamname[STRINGMAXLEN_IMAGE_NAME - 1] = '\0';
    }

    processinfo->triggermissedframe_cumul = 0;
    processinfo->trigggertimeoutcnt       = 0;
    processinfo->triggerstatus            = 0;
    processinfo->trigger_t0_ns            = 0;
    processinfo->trigger_period_ns        = 0;

    // This is where the 0 -> default timeout rule is applied; a configured timeout is kept
    if (processinfo->triggertimeout.tv_sec == 0 && processinfo->triggertimeout.tv_nsec == 0)
    {
        processinfo->triggertimeout = ns_to_timespec(PROCESSINFO_TRIGGERTIMEOUT_DEFAULT_NS);
    }

    processinfo->triggermode = triggermode;

    int is_semaphore = (triggermode == PROCESSINFO_TRIGGERMODE_SEMAPHORE ||
                        triggermode == PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS ||
                        triggermode == PROCESSINFO_TRIGGERMODE_SEMAPHORE_PREDICT);
    int needs_image  = trig_mode_is_image_based(triggermode);

    if (is_semaphore && semindexrequested < -1)
    {
        PRINT_ERROR("invalid semaphore index %d", semindexrequested);
        return RETURN_FAILURE;
    }
    if (needs_image && image == NULL)
    {
        PRINT_ERROR("missing trigger image");
        return RETURN_FAILURE;
    }

    switch (triggermode)
    {
    case PROCESSINFO_TRIGGERMODE_CNT0:
        DEBUG_TRACEPOINT("trigger mode %d = cnt0", PROCESSINFO_TRIGGERMODE_CNT0);
        processinfo->triggerstreamcnt = image->md->cnt0;
        break;

    case PROCESSINFO_TRIGGERMODE_CNT1:
        DEBUG_TRACEPOINT("trigger mode %d = cnt1", PROCESSINFO_TRIGGERMODE_CNT1);
        processinfo->triggerstreamcnt = image->md->cnt1;
        break;

    case PROCESSINFO_TRIGGERMODE_CNT2:
        DEBUG_TRACEPOINT("trigger mode %d = cnt2", PROCESSINFO_TRIGGERMODE_CNT2);
        processinfo->triggerstreamcnt = image->md->cnt0;
        break;

    case PROCESSINFO_TRIGGERMODE_IMMEDIATE:
        DEBUG_TRACEPOINT("trigger mode %d = immediate", PROCESSINFO_TRIGGERMODE_IMMEDIATE);
        processinfo->triggerstreamcnt = 0;
        break;

    case PROCESSINFO_TRIGGERMODE_DELAY:
        DEBUG_TRACEPOINT("trigger mode %d = time delay", PROCESSINFO_TRIGGERMODE_DELAY);
        processinfo->triggerstreamcnt = 0;
        break;

    case PROCESSINFO_TRIGGERMODE_ON_CLOCK:
        DEBUG_TRACEPOINT("trigger mode %d = on clock", PROCESSINFO_TRIGGERMODE_ON_CLOCK);
        processinfo->triggerstreamcnt = 0;
        break;

    case PROCESSINFO_TRIGGERMODE_SEMAPHORE:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PREDICT:
        DEBUG_TRACEPOINT("trigger mode %d = semaphore %d", triggermode, semindexrequested);
        processinfo->triggersem = ImageStreamIO_getsemwaitindex(image, semindexrequested);
        if (processinfo->triggersem == -1)
        {
            PRINT_ERROR("fallback to CNT0 triggermode (busywait)");
            processinfo->triggermode      = PROCESSINFO_TRIGGERMODE_CNT0;
            processinfo->triggerstreamcnt = image->md->cnt0;
        }
        else
        {
            image->semReadPID[processinfo->triggersem] = getpid();
            /* Flush pre-existing posts so the loop starts on new frames after activation */
            ImageStreamIO_semflush(image, processinfo->triggersem);
        }
        break;

    default:
        break;
    }

    DEBUG_TRACE_FEXIT();
    return RETURN_SUCCESS;
}


/** @brief Wait on a stream
 *
 */
errno_t processinfo_waitoninputstream(PROCESSINFO *processinfo)
{
    IMAGE *image = processinfo->trigger_image;
    int    status;
    processinfo->triggermissedframe = 0;

    if (processinfo->triggermode == PROCESSINFO_TRIGGERMODE_IMMEDIATE)
    {
        processinfo->triggerstatus = PROCESSINFO_TRIGGERSTATUS_RECEIVED;
        return RETURN_SUCCESS;
    }

    if (trig_mode_is_image_based(processinfo->triggermode))
    {
        // init checks this, but FPS runtime triggermode changes may become a thing.
        if (image == NULL)
        {
            return RETURN_FAILURE;
        }
    }
    else if (processinfo->triggermode != PROCESSINFO_TRIGGERMODE_DELAY &&
             processinfo->triggermode != PROCESSINFO_TRIGGERMODE_ON_CLOCK)
    {
        return RETURN_FAILURE;
    }

    processinfo->triggerstatus = PROCESSINFO_TRIGGERSTATUS_WAITING;

    switch (processinfo->triggermode)
    {
    case PROCESSINFO_TRIGGERMODE_CNT0:
        status = _trig_wait_cnt(processinfo, &image->md->cnt0);
        break;
    case PROCESSINFO_TRIGGERMODE_CNT1:
        status = _trig_wait_cnt(processinfo, &image->md->cnt1);
        break;
    case PROCESSINFO_TRIGGERMODE_CNT2:
        status = _trig_wait_cnt2(processinfo, image);
        break;
    case PROCESSINFO_TRIGGERMODE_DELAY:
        status = _trig_wait_delay(processinfo);
        break;
    case PROCESSINFO_TRIGGERMODE_ON_CLOCK:
        status = _trig_wait_on_clock(processinfo);
        break;
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS:
        status = _trig_wait_semaphore(processinfo, image);
        break;
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PREDICT:
        status = _trig_wait_sem_predict(processinfo, image);
        break;
    default: // unreachable: filtered by the first switch
        return RETURN_FAILURE;
    }

    processinfo->triggermissedframe_cumul += processinfo->triggermissedframe;
    processinfo->triggerstatus = status;

    return RETURN_SUCCESS;
}
