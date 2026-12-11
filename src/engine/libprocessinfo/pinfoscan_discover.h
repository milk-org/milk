// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_discover.h
 * @brief Processinfo discovery: proc.NAME.PID.shm directory iterator
 */

#ifndef PINFOSCAN_DISCOVER_H
#define PINFOSCAN_DISCOVER_H

#include <dirent.h>

#include "milkDebugTools.h"
#include "processinfo.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct
{
    char  pname[STRINGMAXLEN_PROCESSINFO_NAME];
    pid_t pid;
    char  path[STRINGMAXLEN_FULLFILENAME];
} pinfoscan_dirent_t;

typedef struct
{
    DIR *dir;
    char procdname[STRINGMAXLEN_DIRNAME];
} pinfoscan_dir_t;

/** @brief Open procdname for iteration; 0 ok, -1 if opendir fails (errno set). */
int pinfoscan_dir_open(pinfoscan_dir_t *it, const char *procdname);

/** @brief Next proc.NAME.PID.shm entry (strict parse); 1 if *e filled, 0 at end. */
int pinfoscan_dir_next(pinfoscan_dir_t *it, pinfoscan_dirent_t *e);

void pinfoscan_dir_close(pinfoscan_dir_t *it);

#ifdef __cplusplus
}
#endif

#endif // PINFOSCAN_DISCOVER_H
