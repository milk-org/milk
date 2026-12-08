// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    processtools_trigger.h
 *
 * @brief   Process triggering
 *
 *
 */

#ifndef _PROCESSTOOLS_TRIGGER_H
#define _PROCESSTOOLS_TRIGGER_H

// input stream triggering modes

// trigger immediately
#define PROCESSINFO_TRIGGERMODE_IMMEDIATE 0

// trigger when cnt0 increments
#define PROCESSINFO_TRIGGERMODE_CNT0 1

// trigger when cnt1 increments
#define PROCESSINFO_TRIGGERMODE_CNT1 2

// trigger when semaphore is posted
#define PROCESSINFO_TRIGGERMODE_SEMAPHORE 3

// trigger after a time delay
#define PROCESSINFO_TRIGGERMODE_DELAY 4

// trigger when semaphore is posted AND propagate the timeout (i.e. enter the execution anyway)
#define PROCESSINFO_TRIGGERMODE_SEMAPHORE_PROP_TIMEOUTS 5

// trigger when cnt0 < cnt2 (demand-driven / flow control)
#define PROCESSINFO_TRIGGERMODE_CNT2 6

// trigger on a fixed clock grid of period triggerdelay (missed ticks are skipped)
#define PROCESSINFO_TRIGGERMODE_ON_CLOCK 7

// semaphore wait that sleeps until shortly before the predicted frame, then spins
#define PROCESSINFO_TRIGGERMODE_SEMAPHORE_PREDICT 8

// trigger is currently waiting for input
#define PROCESSINFO_TRIGGERSTATUS_WAITING 1
// trigger has been received and we're executing the loop
#define PROCESSINFO_TRIGGERSTATUS_RECEIVED 2
// trigger has not been received but we've skipped out of the wait into the execution of the loop
#define PROCESSINFO_TRIGGERSTATUS_TIMEDOUT 3

// trigger timeout used when triggertimeout is 0/0
#define PROCESSINFO_TRIGGERTIMEOUT_DEFAULT_NS 2000000000LL

#include "processinfo.h"
#include "timeutils.h"
#include "ImageStreamIO/ImageStruct.h"

errno_t processinfo_waitoninputstream_init(PROCESSINFO *processinfo,
                                           IMAGE       *image,
                                           int          triggermode,
                                           int          semindexrequested);

errno_t processinfo_waitoninputstream(PROCESSINFO *processinfo);

#define PROCINFO_TRIGGER_DELAYUS(delayus)                                                         \
    do                                                                                            \
    {                                                                                             \
        processinfo_waitoninputstream_init(processinfo, NULL, PROCESSINFO_TRIGGERMODE_DELAY, -1); \
        processinfo->triggerdelay = ns_to_timespec((int64_t) ((delayus) * 1000));                 \
    } while (0)

#endif
