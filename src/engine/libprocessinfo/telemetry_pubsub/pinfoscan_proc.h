// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_proc.h
 * @brief /proc readers (per-thread scheduling stats, IRQ counters) with held file descriptors
 */

#ifndef PINFOSCAN_PROC_H
#define PINFOSCAN_PROC_H

#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define PINFOSCAN_MAXTASK 1024

enum
{
    PINFOSCAN_SCHED_SCHEDSTAT = 0x1,
    PINFOSCAN_SCHED_CTXSW     = 0x2,
    PINFOSCAN_SCHED_CPU       = 0x4
};

typedef struct
{
    pid_t tid;
    int   fd_schedstat, fd_stat, fd_status;
} pinfoscan_task_t;

typedef struct
{
    pid_t            pid;
    int              mask;
    int              ntask;
    pinfoscan_task_t task[PINFOSCAN_MAXTASK];
} pinfoscan_proc_t;

typedef struct
{
    int32_t  tid, cpu;
    uint64_t run_ns, wait_ns, nslices, ctxsw_vol, ctxsw_nonvol;
} pinfoscan_sched_row_t; // 48 B

_Static_assert(sizeof(pinfoscan_sched_row_t) == 48, "pinfoscan_sched_row_t must be 48 bytes");

/** @brief Enumerate /proc/<pid>/task and open the fds needed by mask. 0 ok, -1 on error. */
int pinfoscan_proc_open(pinfoscan_proc_t *pp, pid_t pid, int mask);

/** @brief Re-enumerate tasks: keep fds of existing tids, open new ones, close vanished ones. */
int pinfoscan_proc_refresh(pinfoscan_proc_t *pp);

void pinfoscan_proc_close(pinfoscan_proc_t *pp);

/**
 * @brief pread each held fd and fill one row per task. Disabled fields = UINT64_MAX, cpu = -1.
 *
 * A task whose read fails is dropped. Returns the number of rows written (<= maxrows).
 */
int pinfoscan_proc_read(pinfoscan_proc_t *pp, pinfoscan_sched_row_t *rows, int maxrows);

/**
 * @brief Read /proc/interrupts or /proc/softirqs from a caller-held fd (pread loop from offset 0).
 *
 * names[l] = line label (truncated to 15 chars), counts[l*ncpu + c]; missing columns are 0.
 * @return number of lines (<= maxlines), -1 on error. *ncpu is set (capped to maxcpu).
 */
int pinfoscan_irq_read(int fd,
                       char (*names)[16],
                       uint64_t *counts,
                       int       maxlines,
                       int       maxcpu,
                       int      *ncpu);

#ifdef __cplusplus
}
#endif

#endif // PINFOSCAN_PROC_H
