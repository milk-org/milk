// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo_signals.c
 * @brief Processinfo signals module
 */

#include <pthread.h>
#include <signal.h>
#include <string.h>
#include <sys/time.h>

#include "milk_forkguard.h"
#include "processinfo_internal.h"
#include "processinfo_procdirname.h"
#include "processinfo_signals.h"

#ifndef CLOCK_MILK
#    define CLOCK_MILK CLOCK_REALTIME
#endif

// 0, or the stop signal caught (SIGINT, SIGTERM, SIGHUP)
static volatile sig_atomic_t stop_signal = 0;

// Non-zero when the 200 ms SIGKILL watchdog may arm (standalone fpsexec, not interactive CLI)
static volatile sig_atomic_t stop_watchdog_armed = 0;

// Grace delay between the first stop signal and the forced SIGKILL
#define STOP_GRACE_USEC 200000

/* The first PI_NB_STOP_SIGNALS end the loop cleanly; then SIGPIPE (ignored), SIGALRM (watchdog),
 * and fatal fault signals (recorded to processinfo / crash record, then re-raised to prev). */
static const int pi_signals[] = { SIGTERM, SIGINT, SIGHUP,  SIGPIPE, SIGALRM,
                                  SIGSEGV, SIGBUS, SIGABRT, SIGFPE,  SIGILL };
#define PI_NB_SIGNALS ((int) (sizeof(pi_signals) / sizeof(pi_signals[0])))
#define PI_IDX_SIGPIPE 3
#define PI_IDX_SIGALRM 4
#define PI_IDX_FATAL_START 5

static struct sigaction pi_prev[PI_NB_SIGNALS]; // dispositions before the first CatchSignals()
static int              pi_depth = 0;           // CatchSignals() calls not yet restored
static pthread_mutex_t  pi_mutex = PTHREAD_MUTEX_INITIALIZER;

static volatile sig_atomic_t pi_crash_info_fd = -1; // processinfo_set_crash_record()
static volatile sig_atomic_t pi_crash_out_fd  = -1;

void processinfo_set_crash_record(int info_fd, int out_fd)
{
    pi_crash_info_fd = info_fd;
    pi_crash_out_fd  = out_fd;
}

/* async-signal-safe: write @a @b "\n" to @fd */
static void pi_crash_line(int fd, const char *a, const char *b)
{
    char   line[64];
    size_t n = 0;

    if (fd < 0)
    {
        return;
    }
    for (const char *s = a; *s != '\0' && n < sizeof(line) - 1; s++)
    {
        line[n++] = *s;
    }
    for (const char *s = b; *s != '\0' && n < sizeof(line) - 1; s++)
    {
        line[n++] = *s;
    }
    line[n++] = '\n';
    (void) !write(fd, line, n);
}

/**
 * @brief Stop signal handler (async-signal-safe).
 *
 * First stop signal: record it and (for standalone fpsexecs) arm the SIGKILL watchdog,
 * so the loop can exit cleanly at its next processinfo_loopstep() (or die after STOP_GRACE_USEC).
 * Second stop signal: restore previous/default disposition and re-raise immediately.
 */
static void processinfo_sig_handler(int signo)
{
    if (stop_signal == 0)
    {
        stop_signal = signo;

        if (stop_watchdog_armed)
        {
            struct itimerval it;
            memset(&it, 0, sizeof(it));
            it.it_value.tv_usec = STOP_GRACE_USEC;
            setitimer(ITIMER_REAL, &it, NULL);
        }
    }
    else
    {
        signal(signo, SIG_DFL);
        raise(signo);
    }
}

/** @brief SIGALRM watchdog handler: the loop did not exit in time. */
static void processinfo_alarm_handler(int signo)
{
    (void) signo;
    raise(SIGKILL);
}

static const char *fatal_signal_name(int signo)
{
    switch (signo)
    {
    case SIGSEGV:
        return "SIGSEGV";
    case SIGBUS:
        return "SIGBUS";
    case SIGABRT:
        return "SIGABRT";
    case SIGFPE:
        return "SIGFPE";
    case SIGILL:
        return "SIGILL";
    }
    return "fatal signal";
}

/* Returning would re-run a faulting instruction forever: record the crash with plain stores (the
 * only async-signal-safe way), then hand the signal to the previous disposition. */
static void MILK_COLD processinfo_fatal_handler(int signo)
{
    PROCESSINFO *pi   = processinfo_self;
    const char  *name = fatal_signal_name(signo);
    pi_crash_line(pi_crash_info_fd, "signal=", name);
    pi_crash_line(pi_crash_out_fd, "=== killed by ", name);
    if (pi != NULL)
    {
        int n        = 0;
        pi->loopstat = PROCESSINFO_LOOPSTAT_CRASHED;
        for (; name[n] != '\0' && n < STRINGMAXLEN_PROCESSINFO_STATUSMSG - 1; n++)
        {
            pi->statusmsg[n] = name[n];
        }
        pi->statusmsg[n] = '\0';
    }

    struct sigaction next;
    sigemptyset(&next.sa_mask);
    next.sa_flags   = 0;
    next.sa_handler = SIG_DFL;
    for (int i = PI_IDX_FATAL_START; i < PI_NB_SIGNALS; i++)
    {
        if (pi_signals[i] == signo && pi_prev[i].sa_handler != SIG_IGN)
        {
            next = pi_prev[i]; // e.g. milk-cli's crash report
        }
    }
    sigaction(signo, &next, NULL);
    raise(signo); // pending until this handler returns
}

/**
 * @brief Catches stop and fault signals so processinfo loops exit cleanly via MILK_PROCINFO_END,
 *        recording faults to processinfo and the unit crash record before re-raising.
 *
 * Ref-counted with processinfo_RestoreSignals(). When no interactive handler was previously
 * installed for SIGINT (standalone fpsexec), a 200 ms SIGKILL watchdog is also armed on the
 * first stop signal.
 */
int processinfo_CatchSignals()
{
    struct sigaction stop_act;
    struct sigaction ign_act;
    struct sigaction alarm_act;
    struct sigaction fatal_act;

    memset(&stop_act, 0, sizeof(stop_act));
    sigemptyset(&stop_act.sa_mask);
    stop_act.sa_handler = processinfo_sig_handler;

    memset(&ign_act, 0, sizeof(ign_act));
    sigemptyset(&ign_act.sa_mask);
    ign_act.sa_handler = SIG_IGN;

    memset(&alarm_act, 0, sizeof(alarm_act));
    sigemptyset(&alarm_act.sa_mask);
    alarm_act.sa_handler = processinfo_alarm_handler;

    memset(&fatal_act, 0, sizeof(fatal_act));
    sigemptyset(&fatal_act.sa_mask);
    fatal_act.sa_flags   = SA_ONSTACK; // uses the caller's alternate stack if it set one
    fatal_act.sa_handler = processinfo_fatal_handler;

    milk_fork_guard(&pi_mutex); // a child forked meanwhile must not get it held
    pthread_mutex_lock(&pi_mutex);
    if (pi_depth++ == 0)
    {
        // a stop requested during an earlier loop of this process must not end this one
        stop_signal = 0;

        for (int i = 0; i < PI_NB_SIGNALS; i++)
        {
            const struct sigaction *act;
            if (i < PI_IDX_SIGPIPE)
            {
                act = &stop_act;
            }
            else if (i == PI_IDX_SIGPIPE)
            {
                act = &ign_act;
            }
            else if (i == PI_IDX_SIGALRM)
            {
                continue; // installed below only when watchdog is armed
            }
            else
            {
                act = &fatal_act;
            }

            if (sigaction(pi_signals[i], act, &pi_prev[i]) == -1)
            {
                printf("\ncan't catch signal %d\n", pi_signals[i]);
            }
        }

        // Only arm the SIGKILL watchdog when SIGINT had default disposition (standalone fpsexec),
        // not inside an interactive milk-cli session that owns SIGINT.
        if (pi_prev[1].sa_handler == SIG_DFL)
        {
            stop_watchdog_armed = 1;
            if (sigaction(SIGALRM, &alarm_act, &pi_prev[PI_IDX_SIGALRM]) == -1)
            {
                printf("\ncan't catch SIGALRM\n");
                stop_watchdog_armed = 0;
            }
        }
        else
        {
            stop_watchdog_armed = 0;
        }
    }
    pthread_mutex_unlock(&pi_mutex);

    return 0;
}

int processinfo_RestoreSignals()
{
    pthread_mutex_lock(&pi_mutex);
    if (pi_depth > 0 && --pi_depth == 0)
    {
        if (stop_watchdog_armed)
        {
            struct itimerval it;
            memset(&it, 0, sizeof(it));
            setitimer(ITIMER_REAL, &it, NULL);
            sigaction(SIGALRM, &pi_prev[PI_IDX_SIGALRM], NULL);
            stop_watchdog_armed = 0;
        }
        for (int i = 0; i < PI_NB_SIGNALS; i++)
        {
            if (i == PI_IDX_SIGALRM)
            {
                continue;
            }
            sigaction(pi_signals[i], &pi_prev[i], NULL);
        }
    }
    pthread_mutex_unlock(&pi_mutex);

    return 0;
}

/** @brief Returns the stop signal caught by processinfo_CatchSignals(), or 0. */
int processinfo_stop_signal(void)
{
    return stop_signal;
}

/**
 * @brief Performs a clean exit for a process info instance.
 */
int processinfo_cleanExit(PROCESSINFO *processinfo)
{
    if (processinfo->loopstat != 4)
    {
        struct timespec tstop;
        struct tm      *tstoptm;
        char            timestring[32];
        char            msgstring[STRINGMAXLEN_PROCESSINFO_STATUSMSG];

        clock_gettime(CLOCK_MILK, &tstop);
        tstoptm = gmtime(&tstop.tv_sec);
        snprintf(timestring, sizeof(timestring), "%02d:%02d:%02d.%03d", tstoptm->tm_hour,
                 tstoptm->tm_min, tstoptm->tm_sec, (int) (0.000001 * (tstop.tv_nsec)));

        int signo = processinfo_stop_signal();
        if (signo != 0)
        {
            // no sigabbrev_np: glibc < 2.32 must be supported
            const char *signame = (signo == SIGINT)    ? "SIGINT"
                                  : (signo == SIGTERM) ? "SIGTERM"
                                                       : "SIGHUP";
            snprintf(msgstring, sizeof(msgstring), "%s at %s", signame, timestring);
            strncpy(processinfo->statusmsg, msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG - 1);
        }
        else if (processinfo->loopstat == 1)
        {
            snprintf(msgstring, sizeof(msgstring), "Loop exit %s", timestring);
            strncpy(processinfo->statusmsg, msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG - 1);
        }
        else if (processinfo->CTRLval == 3) // loop exit from processinfo control
        {
            snprintf(msgstring, sizeof(msgstring), "CTRLexit %s", timestring);
            strncpy(processinfo->statusmsg, msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG - 1);
        }

        processinfo->loopstat = 3; // clean exit
    }

    // Remove processinfo shm file on clean exit
    char procdname[STRINGMAXLEN_DIRNAME];
    processinfo_procdirname(procdname);

    char SM_fname[STRINGMAXLEN_FULLFILENAME];
    WRITE_FULLFILENAME(SM_fname, "%s/proc.%s.%06d.shm", procdname, processinfo->name,
                       processinfo->PID);
    remove(SM_fname);

    if (processinfo_self == processinfo)
    {
        processinfo_self = NULL; // its file is gone: a later crash has nothing to record
    }

    return 0;
}
