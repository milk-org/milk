// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_ring.h
 * @brief Read-only access to the processinfo timing ring (snapshot position + row copy)
 *
 * Ring position P = bufcnt * PROCESSINFO_NBtimer + timerindex; entry P lives at index
 * P % PROCESSINFO_NBtimer.
 */

#ifndef PINFOSCAN_RING_H
#define PINFOSCAN_RING_H

#include "processinfo.h"

#ifdef __cplusplus
extern "C"
{
#endif

#define PINFOSCAN_HALF (PROCESSINFO_NBtimer / 2)

typedef struct
{
    int64_t ttrigger_ns, texecstart_ns, texecend_ns;
} pinfoscan_row_t; // 24 B

typedef struct
{
    uint64_t pos;
    uint32_t futexval;
} pinfoscan_snap_t;

/**
 * @brief Load tlm_futex (= n) and derive the position of the n-th notification:
 *        pos = n * PINFOSCAN_HALF - 1 (see PROCESSINFO.tlm_futex).
 *
 * n == 0 (no notification yet): futexval = 0 and pos = 0; callers must test futexval.
 */
void pinfoscan_snap_read(const PROCESSINFO *p, pinfoscan_snap_t *s);

/**
 * @brief Live position from the non-atomic (timingbuffercnt, timerindex) pair.
 *
 * Picks the candidate (b-1, b, b+1)*NBtimer + i lying in [cur, cur+NBtimer); returns cur if none.
 */
uint64_t pinfoscan_live_pos(const PROCESSINFO *p, uint64_t cur);

/**
 * @brief Copy entries first..last inclusive (1 <= last-first+1 <= PINFOSCAN_HALF).
 *
 * @return -1 if tlm_futex != futexval_expect afterwards (slots may have been overwritten),
 *         else the number of rows, with *valid_mask bit j set if row j is valid. Invalid rows
 *         are zeroed.
 */
int pinfoscan_ring_copy(const PROCESSINFO *p,
                        uint64_t           first,
                        uint64_t           last,
                        uint32_t           futexval_expect,
                        pinfoscan_row_t   *rows,
                        uint64_t          *valid_mask);

#ifdef __cplusplus
}
#endif

#endif // PINFOSCAN_RING_H
