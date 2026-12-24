// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file compute_nb_image.c
 * @brief Compute nb image module
 */

/**
 * @file    compute_nb_image.c
 */

#include "libmilkdata/milkdata.h"
#include "COREMOD_memory/COREMOD_memory.h"

/**
 * @brief Count the number of active images.
 */
long compute_nb_image()
{
    long image_count = 0;

    for (imageID i = 0; i < dcnimg; i++)
    {
        if (dcimg[i].used == 1)
        {
            image_count++;
        }
    }

    return image_count;
}
