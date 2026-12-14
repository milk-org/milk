// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file find_streams.h
 * @brief List the shared memory streams of the SHM directory
 *
 * Used by COREMOD_memory (read_shmimall, shmim_purge) and by milk-streamCTRL.
 * Self-contained on purpose: milk-streamCTRL is built without milkDebugTools.h.
 */

#ifndef COREMOD_MEMORY_FIND_STREAMS_H
#define COREMOD_MEMORY_FIND_STREAMS_H

#include <stdint.h>
#include <stdlib.h>
#include <sys/types.h>

#define STRINGMAXLEN_STREAMINFO_NAME 100
#define streamOpenNBpid_MAX 100

typedef struct
{
    char sname[STRINGMAXLEN_STREAMINFO_NAME]; // stream name
    int  SymLink;

    // if stream is sym link, resolve link name
    char linkname[STRINGMAXLEN_STREAMINFO_NAME];

    // ISIO return value from command
    // ImageStreamIO_read_sharedmem_image_toIMAGE
    int ISIOretval;

    long ID; // imageID

    pid_t streamOpenPID[streamOpenNBpid_MAX];
    int   streamOpenPID_cnt;
    int   streamOpenPID_cnt1; // number of processes accessing stream
    int   streamOpenPID_status;

    int datatype;

    double updatevalue; // higher value = more actively recent updates [Hz]
    double updatevalue_frozen;

    long long cnt0; // used to check if cnt0 has changed
    long      deltacnt0;
    int       erased;

    double last_wave_t; /* CLOCK_MONOTONIC seconds of last deltacnt0 != 0 */

    /* 1-second block average of update frequency */
    uint64_t cnt0_avg_start; /* cnt0 at start of current 1-s window */
    double   t_avg_start;    /* CLOCK_MONOTONIC time of window start */
    double   frequ_disp;     /* averaged Hz displayed in TUI */

} STREAMINFO;

/**
 * streamctrl_get_shmdir - return the SHM directory path.
 *
 * Reads $MILK_SHM_DIR if set, otherwise returns "/dev/shm".
 */
static inline const char *streamctrl_get_shmdir(void)
{
    const char *d = getenv("MILK_SHM_DIR");
    if (d != NULL && d[0] != '\0')
    {
        return d;
    }
    return "/dev/shm";
}

int find_streams(STREAMINFO *streaminfo, int filter, const char *__restrict namefilter);

#endif
