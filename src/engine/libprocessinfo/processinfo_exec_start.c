// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo_exec_start.c
 * @brief Processinfo exec start module
 */


#include "processinfo_internal.h"
#include "processinfo_WriteMessage.h"
#include "processtools_trigger.h"
#include "timeutils.h"

#ifndef CLOCK_MILK
#    define CLOCK_MILK CLOCK_REALTIME
#endif


/**
 * @brief Signals the start of execution for a process.
 */
int processinfo_exec_start(PROCESSINFO *processinfo)
{
    DEBUG_TRACEPOINT(" ");
    if (processinfo->MeasureTiming == 1)
    {
        processinfo->timerindex++;
        if (processinfo->timerindex == PROCESSINFO_NBtimer)
        {
            processinfo->timerindex = 0;
            processinfo->timingbuffercnt++;
        }

        clock_gettime(CLOCK_MILK, &processinfo->texecstart[processinfo->timerindex]);

        // writetime is stamped by ImageStreamIO_UpdateIm before the semaphore post; it is
        // read here, so a frame written between wake-up and exec_start would be recorded
        // instead (accepted).
        {
            struct timespec tt = { 0, 0 };
            if (trig_mode_is_image_based(processinfo->triggermode) &&
                processinfo->trigger_image != NULL)
            {
                tt = processinfo->trigger_image->md->writetime;
            }
            else if (processinfo->triggermode == PROCESSINFO_TRIGGERMODE_ON_CLOCK)
            {
                tt = ns_to_timespec(processinfo->trigger_t0_ns);
            }
            processinfo->ttrigger[processinfo->timerindex] = tt;
        }

        if (processinfo->dtiter_limit_enable != 0)
        {
            long dtiter;
            int  timerindexlast;

            if (processinfo->timerindex == 0)
            {
                timerindexlast = PROCESSINFO_NBtimer - 1;
            }
            else
            {
                timerindexlast = processinfo->timerindex - 1;
            }

            dtiter = timespec_diff_ns(processinfo->texecstart[timerindexlast],
                                      processinfo->texecstart[processinfo->timerindex]);

            if (dtiter > processinfo->dtiter_limit_value)
            {
                char msgstring[STRINGMAXLEN_PROCESSINFO_STATUSMSG];

                {
                    int slen = snprintf(msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG,
                                        "dtiter %4ld  %4d %6.1f us  > %6.1f us",
                                        processinfo->dtiter_limit_cnt, processinfo->timerindex,
                                        0.001 * dtiter, 0.001 * processinfo->dtiter_limit_value);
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

                if (processinfo->dtiter_limit_enable == 2) // pause process due to timing limit
                {
                    processinfo->CTRLval = 1;
                    snprintf(msgstring, STRINGMAXLEN_PROCESSINFO_STATUSMSG, "dtiter lim -> paused");
                    processinfo_WriteMessage(processinfo, msgstring);
                }
                processinfo->dtiter_limit_cnt++;
            }
        }
    }
    DEBUG_TRACEPOINT(" ");
    return 0;
}
