// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo_signals.h
 * @brief Processinfo signals module
 */

#ifndef _PROCESSINFO_SIGNALS_H
#define _PROCESSINFO_SIGNALS_H

#include "processinfo.h"


int processinfo_CatchSignals();
int processinfo_stop_signal(void);

int processinfo_cleanExit(PROCESSINFO *processinfo);

#endif
