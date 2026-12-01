// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    processinfo_globals.c
 * @brief   Global variables for processinfo library
 */

#include "processinfo.h"

// List of active processes in shared memory
PROCESSINFOLIST *pinfolist = NULL;

pid_t CLIPID = 0;
