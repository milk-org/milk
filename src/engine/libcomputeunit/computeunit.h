// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    computeunit.h
 * @brief   libcomputeunit umbrella header: FPS runtime API
 */

#ifndef COMPUTEUNIT_H
#define COMPUTEUNIT_H

#include "fps.h"
#include "libmilkdata/milkdata.h"

#include "fps_cli_binding.h"
#include "fps_cli_init.h"
#include "fps_cli_sync.h"
#include "fps_modulevars_resync.h"
#include "fps_lifecycle.h"

#include "fps_FPCONFsetup.h"
#include "fps_FPCONFloopstep.h"
#include "fps_FPCONFexit.h"
#include "fps_RUNexit.h"
#include "fps_CONFstart.h"
#include "fps_CONFstop.h"
#include "fps_RUNstart.h"
#include "fps_RUNstop.h"

#include "fps_processinfo.h"
#include "fps_processinfo_entries.h"
#include "fps_unit_startstop.h"

/**
 * @brief Command-line driver of every fpsexec; implemented in core/fps_standalone_main.c.
 *
 * @return process exit code
 */
int fpsexec_main_function(int              argc,
                          char            *argv[],
                          FPS_APP_INFO    *APP_INFO,
                          FPS_CLI_BINDING  bindings[],
                          int              nb_bindings,
                          CLICMDARGDEF     farg[],
                          fps_compute_fn   COMPUTE_FN,
                          fps_confcheck_fn CONFCHECK_FN);

/** fps_chdir_workdir() - enter the work directory of FPS @fps_name, where its unit runs and its
 * relative paths resolve (nothing for a local or missing FPS); 0, or -1 after saying why not. */
int fps_chdir_workdir(const char *fps_name);
#endif /* COMPUTEUNIT_H */
