// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_ring.c
 * @brief Read-only access to the processinfo timing ring (snapshot position + row copy)
 */

#include <string.h>

#include "pinfoscan_ring.h"

static inline int64_t pinfoscan_ts_ns(const struct timespec *t)
{
    return (int64_t) t->tv_sec * 1000000000LL + (int64_t) t->tv_nsec;
}

/**
 * @brief Derive the position of the last notification from tlm_futex (single load).
 */
void pinfoscan_snap_read(const PROCESSINFO *p, pinfoscan_snap_t *s)
{
    uint32_t n = __atomic_load_n(&p->tlm_futex, __ATOMIC_ACQUIRE);
    // n == 0: no notification yet, pos is meaningless (left at 0)
    s->pos      = (n == 0) ? 0 : (uint64_t) n * PINFOSCAN_HALF - 1;
    s->futexval = n;
}

/**
 * @brief Resolve the live ring position within the window [cur, cur + NBtimer).
 */
uint64_t pinfoscan_live_pos(const PROCESSINFO *p, uint64_t cur)
{
    int bi = __atomic_load_n(&p->timingbuffercnt, __ATOMIC_RELAXED);
    int i  = __atomic_load_n(&p->timerindex, __ATOMIC_RELAXED);
    if (bi < 0 || i < 0 || i >= PROCESSINFO_NBtimer)
    {
        return cur;
    }
    uint64_t b = (uint64_t) bi;
    for (int k = -1; k <= 1; k++)
    {
        if (k == -1 && b == 0)
        {
            continue;
        }
        uint64_t cand = (b + (uint64_t) k) * PROCESSINFO_NBtimer + (uint64_t) i;
        if (cand >= cur && cand < cur + PROCESSINFO_NBtimer)
        {
            return cand;
        }
    }
    return cur;
}

/**
 * @brief Copy and validate ring entries first..last; discard if the producer lapped us.
 */
int pinfoscan_ring_copy(const PROCESSINFO *p,
                        uint64_t           first,
                        uint64_t           last,
                        uint32_t           futexval_expect,
                        pinfoscan_row_t   *rows,
                        uint64_t          *valid_mask)
{
    if (last < first || last - first + 1 > PINFOSCAN_HALF)
    {
        return -1;
    }
    int n = (int) (last - first + 1);

    for (int j = 0; j < n; j++)
    {
        int idx               = (int) ((first + (uint64_t) j) % PROCESSINFO_NBtimer);
        rows[j].ttrigger_ns   = pinfoscan_ts_ns(&p->ttrigger[idx]);
        rows[j].texecstart_ns = pinfoscan_ts_ns(&p->texecstart[idx]);
        rows[j].texecend_ns   = pinfoscan_ts_ns(&p->texecend[idx]);
    }

    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&p->tlm_futex, __ATOMIC_RELAXED) != futexval_expect)
    {
        return -1;
    }

    uint64_t mask = 0;
    int64_t  prev = 0;
    for (int j = 0; j < n; j++)
    {
        int64_t s  = rows[j].texecstart_ns;
        int     ok = (s != 0) && (rows[j].texecend_ns >= s) && (j == 0 || s > prev);
        prev       = s;
        if (ok)
        {
            mask |= 1ULL << j;
        }
        else
        {
            memset(&rows[j], 0, sizeof(rows[j]));
        }
    }
    *valid_mask = mask;
    return n;
}
