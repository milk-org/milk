// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo_exec_end.c
 * @brief Processinfo exec end module
 */


#include "pinfoscan_futex.h"
#include "processinfo_internal.h"
#include "processinfo_WriteMessage.h"
#include "timeutils.h"

#ifndef CLOCK_MILK
#    define CLOCK_MILK CLOCK_REALTIME
#endif


/**
 * @brief Publish telemetry snapshot and wake futex waiters (shared futexes).
 */
static void processinfo_tlm_notify(PROCESSINFO *processinfo)
{
    // NB: not posix, but processinfo is not fully posix yet.
    __atomic_store_n(&processinfo->tlm_snap_pos,
                     processinfo->timingbuffercnt * PROCESSINFO_NBtimer +
                         (uint64_t) processinfo->timerindex,
                     __ATOMIC_RELAXED);
    __atomic_fetch_add(&processinfo->tlm_futex, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&processinfo->tlm_waiters, __ATOMIC_SEQ_CST) != 0)
    {
        pinfoscan_futex_wake(&processinfo->tlm_futex);
    }
    if (pinfolist != NULL)
    {
        __atomic_fetch_add(&pinfolist->doorbell, 1, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&pinfolist->waiters, __ATOMIC_SEQ_CST) != 0)
        {
            pinfoscan_futex_wake(&pinfolist->doorbell);
        }
    }
}


/**
 * @brief Signals the end of execution for a process in the process info system.
 */
int processinfo_exec_end(PROCESSINFO *processinfo)
{
    DEBUG_TRACEPOINT("End of execution loop, measure timing = %d", processinfo->MeasureTiming);
    if (processinfo->MeasureTiming == 1)
    {
        clock_gettime(CLOCK_MILK, &processinfo->texecend[processinfo->timerindex]);

        if ((processinfo->timerindex + 1) % (PROCESSINFO_NBtimer / 2) == 0)
        {
            processinfo_tlm_notify(processinfo);
        }

        if (processinfo->dtexec_limit_enable != 0)
        {
            long dtexec;

            dtexec = timespec_diff_ns(processinfo->texecstart[processinfo->timerindex],
                                      processinfo->texecend[processinfo->timerindex]);

            if (dtexec > processinfo->dtexec_limit_value)
            {
                char msgstring[STRINGMAXLEN_PROCESSINFO_STATUSMSG];

                {
                    int slen = snprintf(msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG,
                                        "dtexec %4ld  %4d %6.1f us  > %6.1f us",
                                        processinfo->dtexec_limit_cnt, processinfo->timerindex,
                                        0.001 * dtexec, 0.001 * processinfo->dtexec_limit_value);
                    if (slen < 1)
                    {
                        PRINT_ERROR("snprintf wrote <1 char");
                        abort(); // can't handle this error any other way
                    }
                    if (slen >= STRINGMAXLEN_PROCESSINFO_STATUSMSG)
                    {
                        PRINT_ERROR("snprintf string truncation");
                        abort(); // can't handle this error any other way
                    }
                }
                processinfo_WriteMessage(processinfo, msgstring);

                if (processinfo->dtexec_limit_enable == 2) // pause process due to timing limit
                {
                    processinfo->CTRLval = 1;
                    {
                        int slen = snprintf(msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG,
                                            "dtexec lim -> paused");
                        if (slen < 1)
                        {
                            PRINT_ERROR("snprintf wrote <1 char");
                            abort(); // can't handle this error any other way
                        }
                        if (slen >= STRINGMAXLEN_PROCESSINFO_STATUSMSG)
                        {
                            PRINT_ERROR("snprintf string "
                                        "truncation");
                            abort(); // can't handle this error any other way
                        }
                    }

                    processinfo_WriteMessage(processinfo, msgstring);
                }
                processinfo->dtexec_limit_cnt++;
            }
        }
    }
    processinfo->loopcnt++;

    return 1;
}
