// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processtools_trigger.c
 *
 *
 */


#include "processinfo_internal.h"
#include "processtools_trigger.h"
#include "ImageStreamIO/ImageStreamIO.h"

/* Per-mode waiters: trig_wait_<mode>(processinfo, image)
 *  pre:  processinfo->triggerstatus == PROCESSINFO_TRIGGERSTATUS_WAITING
 *        processinfo->triggermissedframe == 0
 *        image != NULL for stream-based modes (checked by the dispatcher)
 *  does: block until the trigger; may update triggerstreamcnt, triggermissedframe,
 *        trigggertimeoutcnt
 *  ret:  PROCESSINFO_TRIGGERSTATUS_RECEIVED or PROCESSINFO_TRIGGERSTATUS_TIMEDOUT
 *  must not touch triggerstatus or triggermissedframe_cumul: the dispatcher owns them */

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
        return 1;
    default:
        return 0;
    }
}


/** @brief Wait for a counter (cnt0 or cnt1) to change; record missed frames */
static int trig_wait_cnt(PROCESSINFO *processinfo, volatile uint64_t *cnt)
{
    while (*cnt == processinfo->triggerstreamcnt)
    {
        // test if new frame exists
        usleep(5);
    }
    processinfo->triggermissedframe = *cnt - processinfo->triggerstreamcnt - 1;
    // update trigger counter
    processinfo->triggerstreamcnt = *cnt;

    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

/** @brief Wait until cnt0 < cnt2 (allowed to proceed)
 *
 * Generally used as a reversed trigger: the trigger stream is the compute
 * unit's own output, and downstream increments cnt2 when it is ready to
 * ingest new data.
 */
static int trig_wait_cnt2(PROCESSINFO *processinfo, IMAGE *image)
{
    while (image->md->cnt0 >= image->md->cnt2)
    {
        // wait until we are allowed to proceed
        usleep(5);
    }
    processinfo->triggermissedframe = 0;

    // update trigger counter
    processinfo->triggerstreamcnt = image->md->cnt0;

    return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
}

/** @brief Return after the fixed delay processinfo->triggerdelay */
static int trig_wait_delay(PROCESSINFO *processinfo)
{
    // Note: nanosleep adds a few x10us of latency on most systems
    nanosleep(&processinfo->triggerdelay, NULL);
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
static int trig_wait_on_clock(PROCESSINFO *processinfo)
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

/** @brief Trigger timeout in ns (the 0 -> default rule is applied in setup) */
static int64_t trig_timeout_ns(const PROCESSINFO *processinfo)
{
    return timespec_to_ns(processinfo->triggertimeout);
}

/** @brief Drain the trigger semaphore; each successful trywait counts a missed frame */
static int trig_sem_drain(PROCESSINFO *processinfo, IMAGE *image)
{
    int semr = 0;
    while (semr == 0)
    {
        // this should only run once, returning semr = -1 with errno = EAGAIN
        // otherwise, we're potentially missing frames
        DEBUG_TRACEPOINT("sem_trywait");
        semr = ImageStreamIO_semtrywait(image, processinfo->triggersem);
        if (semr == 0)
        {
            processinfo->triggermissedframe++;
        }
    }
    return processinfo->triggermissedframe;
}

/** @brief Timed wait on the trigger semaphore until an absolute CLOCK_MILK deadline in ns */
static int trig_sem_timedwait(PROCESSINFO *processinfo, IMAGE *image, int64_t deadline_ns)
{
    // Quirk (preserved): semr == -1 with an errno other than ETIMEDOUT/EINTR leaves RECEIVED
    int             status = PROCESSINFO_TRIGGERSTATUS_RECEIVED;
    struct timespec ts     = ns_to_timespec(deadline_ns);

    int semr = ImageStreamIO_semtimedwait(image, processinfo->triggersem, &ts);
    if (semr == -1)
    {
        if (errno == ETIMEDOUT)
        {
            // timeout condition
            processinfo->trigggertimeoutcnt++;
            status = PROCESSINFO_TRIGGERSTATUS_TIMEDOUT;
        }
        else if (errno == EINTR)
        {
            // interrupted by a signal: like a timeout, so no compute iteration runs,
            // but not counted as one. processinfo_loopstep() sees the stop signal.
            status = PROCESSINFO_TRIGGERSTATUS_TIMEDOUT;
        }
    }
    return status;
}

/** @brief Semaphore wait (SEMAPHORE and SEMAPHORE_PROP_TIMEOUTS): drain, then timed wait */
static int trig_wait_semaphore(PROCESSINFO *processinfo, IMAGE *image)
{
    DEBUG_TRACEPOINT("wait on semaphore");

    // get current time (before draining)
    struct timespec ts;
    if (clock_gettime(CLOCK_MILK, &ts) == -1)
    {
        PRINT_ERROR("clock_gettime: %s", strerror(errno));
        exit(EXIT_FAILURE);
    }

    // is semaphore at zero ?
    DEBUG_TRACEPOINT("test sem status");
    // expected state: NBmissedframe = 0, semr = -1, errno = EAGAIN
    // missed frame state: NBmissedframe>0, semr = -1, errno = EAGAIN
    int missed = trig_sem_drain(processinfo, image);
    DEBUG_TRACEPOINT("triggermissedframe = %d", processinfo->triggermissedframe);
    if (missed != 0)
    {
        return PROCESSINFO_TRIGGERSTATUS_RECEIVED;
    }

    DEBUG_TRACEPOINT("timedwait");
    return trig_sem_timedwait(processinfo, image,
                              timespec_to_ns(ts) + trig_timeout_ns(processinfo));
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

    // Set requested triggermode
    processinfo->triggermode = triggermode;

    // modes that need a trigger image
    int is_semaphore = (triggermode == PROCESSINFO_TRIGGERMODE_SEMAPHORE ||
                        triggermode == PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS);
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
        // trigger on cnt0 < cnt2
        processinfo->triggerstreamcnt = image->md->cnt0;
        break;

    case PROCESSINFO_TRIGGERMODE_IMMEDIATE:
        DEBUG_TRACEPOINT("trigger mode %d = immediate", PROCESSINFO_TRIGGERMODE_IMMEDIATE);
        // immmediate trigger
        processinfo->triggerstreamcnt = 0;
        break;

    case PROCESSINFO_TRIGGERMODE_DELAY:
        DEBUG_TRACEPOINT("trigger mode %d = time delay", PROCESSINFO_TRIGGERMODE_DELAY);
        // time wait
        processinfo->triggerstreamcnt = 0;
        break;

    case PROCESSINFO_TRIGGERMODE_ON_CLOCK:
        DEBUG_TRACEPOINT("trigger mode %d = on clock", PROCESSINFO_TRIGGERMODE_ON_CLOCK);
        processinfo->triggerstreamcnt = 0;
        break;

    case PROCESSINFO_TRIGGERMODE_SEMAPHORE:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS:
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
        // return immediately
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
        status = trig_wait_cnt(processinfo, &image->md->cnt0);
        break;
    case PROCESSINFO_TRIGGERMODE_CNT1:
        status = trig_wait_cnt(processinfo, &image->md->cnt1);
        break;
    case PROCESSINFO_TRIGGERMODE_CNT2:
        status = trig_wait_cnt2(processinfo, image);
        break;
    case PROCESSINFO_TRIGGERMODE_DELAY:
        status = trig_wait_delay(processinfo);
        break;
    case PROCESSINFO_TRIGGERMODE_ON_CLOCK:
        status = trig_wait_on_clock(processinfo);
        break;
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE:
    case PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS:
        status = trig_wait_semaphore(processinfo, image);
        break;
    default: // unreachable: filtered by the first switch
        return RETURN_FAILURE;
    }

    processinfo->triggermissedframe_cumul += processinfo->triggermissedframe;
    processinfo->triggerstatus = status;

    return RETURN_SUCCESS;
}
