// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_slot.h
 * @brief milk-procinfo-tlm: pinfolist link and per-slot processinfo mappings
 */

#ifndef PINFOSCAN_SLOT_H
#define PINFOSCAN_SLOT_H

#include <stdint.h>
#include <sys/types.h>

#include "processinfo.h"

/** @brief Map the machine pinfolist read-write; NULL on failure. */
PROCESSINFOLIST *pinfoscan_list_link(int *fd);
void             pinfoscan_list_close(PROCESSINFOLIST *list, int fd);

typedef struct
{
    long         pindex;
    pid_t        pid;
    int64_t      createtime_ns; // from PROCESSINFO.createtime
    char         pname[STRINGMAXLEN_PROCESSINFO_NAME];
    PROCESSINFO *pinfo; // read-only mapping
    int          fd;
} pinfoscan_slot_t;

/** @brief Open slot pindex if list->active[pindex]==1 (read-only map); 0 ok, -1 otherwise. */
int  pinfoscan_slot_open(const PROCESSINFOLIST *list, long pindex, pinfoscan_slot_t *slot);
void pinfoscan_slot_close(pinfoscan_slot_t *slot);

/**
 * @brief 1 if the slot is no longer valid: inactive, PID changed, createtime changed, or PID dead.
 */
int pinfoscan_slot_stale(const PROCESSINFOLIST *list, const pinfoscan_slot_t *slot);

#endif // PINFOSCAN_SLOT_H
