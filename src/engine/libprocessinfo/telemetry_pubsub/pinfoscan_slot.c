// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_slot.c
 * @brief milk-procinfo-tlm: pinfolist link and per-slot processinfo mappings
 */

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "milkDebugTools.h"
#include "pinfoscan_slot.h"
#include "processinfo_procdirname.h"
#include "processinfo_shm_close.h"
#include "processinfo_shm_link.h"

/**
 * @brief Map the machine pinfolist read-write; NULL on failure.
 */
PROCESSINFOLIST *pinfoscan_list_link(int *fd)
{
    char procdname[STRINGMAXLEN_DIRNAME];
    char path[STRINGMAXLEN_FULLFILENAME];
    processinfo_procdirname(procdname);
    snprintf(path, sizeof(path), "%s/processinfo.list.shm", procdname);

    PROCESSINFO *p = processinfo_shm_link(path, fd);
    if (p == (PROCESSINFO *) MAP_FAILED)
    {
        return NULL;
    }
    return (PROCESSINFOLIST *) p;
}

/**
 * @brief Unmap and close a pinfolist mapped by pinfoscan_list_link().
 */
void pinfoscan_list_close(PROCESSINFOLIST *list, int fd)
{
    munmap(list, sizeof(PROCESSINFOLIST));
    close(fd);
}

/**
 * @brief Open slot pindex if active (read-only map of its processinfo file).
 */
int pinfoscan_slot_open(const PROCESSINFOLIST *list, long pindex, pinfoscan_slot_t *slot)
{
    if (pindex < 0 || pindex >= PROCESSINFOLISTSIZE || list->active[pindex] != 1)
    {
        return -1;
    }

    char procdname[STRINGMAXLEN_DIRNAME];
    char path[STRINGMAXLEN_FULLFILENAME];
    processinfo_procdirname(procdname);

    pid_t pid = list->PIDarray[pindex];
    snprintf(slot->pname, sizeof(slot->pname), "%s", list->pnamearray[pindex]);
    snprintf(path, sizeof(path), "%s/proc.%s.%06d.shm", procdname, slot->pname, (int) pid);

    int          fd;
    PROCESSINFO *p = processinfo_shm_link_ro(path, &fd);
    if (p == (PROCESSINFO *) MAP_FAILED)
    {
        return -1;
    }

    slot->pindex = pindex;
    slot->pid    = pid;
    slot->createtime_ns =
        (int64_t) p->createtime.tv_sec * 1000000000LL + (int64_t) p->createtime.tv_nsec;
    slot->pinfo = p;
    slot->fd    = fd;
    return 0;
}

/**
 * @brief Unmap and close a slot opened by pinfoscan_slot_open().
 */
void pinfoscan_slot_close(pinfoscan_slot_t *slot)
{
    if (slot->pinfo != NULL)
    {
        processinfo_shm_close(slot->pinfo, slot->fd);
        slot->pinfo = NULL;
        slot->fd    = -1;
    }
}

/**
 * @brief 1 if the slot no longer refers to the same live processinfo.
 */
int pinfoscan_slot_stale(const PROCESSINFOLIST *list, const pinfoscan_slot_t *slot)
{
    long i = slot->pindex;
    if (list->active[i] != 1 || list->PIDarray[i] != slot->pid)
    {
        return 1;
    }
    int64_t ct = (int64_t) slot->pinfo->createtime.tv_sec * 1000000000LL +
                 (int64_t) slot->pinfo->createtime.tv_nsec;
    if (ct != slot->createtime_ns)
    {
        return 1;
    }
    if (kill(slot->pid, 0) == -1 && errno == ESRCH)
    {
        return 1;
    }
    return 0;
}
