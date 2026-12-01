// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file fpsexec_main.c
 * @brief main() of an fpsexec, built once per runnable with -DUNIT=<runnable symbol>.
 *
 * In-tree modules get this stub generated from their EXPORT_FPSEXEC lines
 * (cmake/milk_runnable.cmake); that CMake helper is not installed, so the example writes it.
 */

#include "milk_skinny_runnable.h"

extern const MILK_RUNNABLE UNIT;

int main(int argc, char *argv[])
{
    return MILK_FPSEXEC_MAIN(argc, argv, &UNIT);
}
