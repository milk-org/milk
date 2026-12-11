// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_discover.c
 * @brief Processinfo discovery: proc.NAME.PID.shm directory iterator
 */

#include <dirent.h>
#include <signal.h>
#include <sys/mman.h>

#include "pinfoscan_discover.h"
#include "processinfo_internal.h"
#include "processinfo_procdirname.h"
#include "processinfo_shm_close.h"
#include "processinfo_shm_link.h"

/**
 * @brief Strictly parse "proc.NAME.PID.shm" (PID after last '.', pid > 0, bounded name).
 *
 * @return 1 on match, 0 otherwise.
 */
static int pinfoscan_parse_fname(const char *fname, char *pname, pid_t *pid)
{
    if (strncmp(fname, "proc.", 5) != 0)
    {
        return 0;
    }
    int flen = (int) strlen(fname);
    if (flen < 10 || strcmp(fname + flen - 4, ".shm") != 0)
    {
        return 0;
    }

    // walk backward from before .shm to the last '.'
    const char *q = fname + flen - 5;
    while (q > fname + 5 && *q != '.')
    {
        q--;
    }
    if (*q != '.')
    {
        return 0;
    }

    pid_t p = (pid_t) atoi(q + 1);
    if (p <= 0)
    {
        return 0;
    }

    int pname_len = (int) (q - (fname + 5));
    if (pname_len <= 0 || pname_len >= STRINGMAXLEN_PROCESSINFO_NAME)
    {
        return 0;
    }

    memcpy(pname, fname + 5, (size_t) pname_len);
    pname[pname_len] = '\0';
    *pid             = p;
    return 1;
}

/**
 * @brief Open procdname for iteration over proc.NAME.PID.shm files.
 */
int pinfoscan_dir_open(pinfoscan_dir_t *it, const char *procdname)
{
    snprintf(it->procdname, sizeof(it->procdname), "%s", procdname);
    it->dir = opendir(procdname);
    return (it->dir == NULL) ? -1 : 0;
}

/**
 * @brief Return the next matching entry; 1 if *e filled, 0 at end of directory.
 */
int pinfoscan_dir_next(pinfoscan_dir_t *it, pinfoscan_dirent_t *e)
{
    struct dirent *entry;
    while ((entry = readdir(it->dir)) != NULL)
    {
        if (pinfoscan_parse_fname(entry->d_name, e->pname, &e->pid))
        {
            snprintf(e->path, sizeof(e->path), "%s/%s", it->procdname, entry->d_name);
            return 1;
        }
    }
    return 0;
}

/**
 * @brief Close the directory iterator.
 */
void pinfoscan_dir_close(pinfoscan_dir_t *it)
{
    if (it->dir != NULL)
    {
        closedir(it->dir);
        it->dir = NULL;
    }
}
