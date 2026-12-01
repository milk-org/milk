// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo_signals.c
 * @brief Processinfo signals module
 */

#include <signal.h>
#include <string.h>
#include <sys/time.h>

#include "processinfo_internal.h"
#include "processinfo_signals.h"
#include "processinfo_procdirname.h"

#ifndef CLOCK_MILK
#    define CLOCK_MILK CLOCK_REALTIME
#endif

// 0, or the stop signal caught (SIGINT, SIGTERM, SIGHUP)
static volatile sig_atomic_t stop_signal = 0;

// Grace delay between the first stop signal and the forced SIGKILL
#define STOP_GRACE_USEC 200000

/**
 * @brief Stop signal handler (async-signal-safe).
 *
 * First stop signal: record it and arm the SIGKILL watchdog, so the loop can exit cleanly
 * at its next processinfo_loopstep() (or the process dies after STOP_GRACE_USEC).
 * Second stop signal: die immediately with the default action.
 */
static void processinfo_sig_handler(int signo)
{
    if (stop_signal == 0)
    {
        stop_signal = signo;

        struct itimerval it;
        memset(&it, 0, sizeof(it));
        it.it_value.tv_usec = STOP_GRACE_USEC;
        setitimer(ITIMER_REAL, &it, NULL);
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

/**
 * @brief Catches the signals that ask a process to stop, so that its processinfo loop exits
 *        through its end (MILK_PROCINFO_END) instead of the process dying mid-loop.
 *
 * Installed by fpsexecs only (fps_generic_run); the milk CLI keeps its own handlers.
 * SIGINT, SIGTERM, SIGHUP set the stop flag read by processinfo_loopstep(); if the process
 * has not exited 200 ms later it is SIGKILLed, and a second stop signal kills it at once.
 * SIGPIPE is ignored. SIGSEGV, SIGBUS and SIGABRT keep their default action.
 */
int processinfo_CatchSignals()
{
    struct sigaction sigact;
    memset(&sigact, 0, sizeof(sigact));
    sigemptyset(&sigact.sa_mask);
    sigact.sa_flags   = 0;
    sigact.sa_handler = processinfo_sig_handler;

    const int signals[] = { SIGINT, SIGTERM, SIGHUP };
    for (size_t i = 0; i < sizeof(signals) / sizeof(signals[0]); i++)
    {
        if (sigaction(signals[i], &sigact, NULL) == -1)
        {
            printf("\ncan't catch %s\n", strsignal(signals[i]));
        }
    }

    sigact.sa_handler = processinfo_alarm_handler;
    if (sigaction(SIGALRM, &sigact, NULL) == -1)
    {
        printf("\ncan't catch SIGALRM\n");
    }

    signal(SIGPIPE, SIG_IGN);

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

    return 0;
}
