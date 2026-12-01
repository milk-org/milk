// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file writer.c
 * @brief Pattern writer: a scrolling 2D sine/cosine pattern, written at about 100 Hz.
 *
 * One MILK_RUNNABLE: CLI command ex03.writer03 and fpsexec milk-fpsexec-example03-writer.
 */

#include <math.h>
#include <unistd.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"

static char     out_name[FUNCTION_PARAMETER_STRMAXLEN] = "stream03";
static uint32_t width                                  = 200;
static uint32_t height                                 = 200;
static float    freq_x                                 = 0.1f;
static float    freq_y                                 = 0.05f;

#define WRITER_PARAMS(X)                                                                  \
    X(".out_name", out_name, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT, "output")        \
    X(".width", &width, FPTYPE_UINT32, 1, FPFLAG_DEFAULT_INPUT, "stream width")           \
    X(".height", &height, FPTYPE_UINT32, 1, FPFLAG_DEFAULT_INPUT, "stream height")        \
    X(".freq_x", &freq_x, FPTYPE_FLOAT32, 1, FPFLAG_DEFAULT_INPUT, "spatial frequency x") \
    X(".freq_y", &freq_y, FPTYPE_FLOAT32, 1, FPFLAG_DEFAULT_INPUT, "spatial frequency y")

MILK_PARAMS_DEFINE(writer03, WRITER_PARAMS);


/** @brief out[y, x] = 0.5 sin((x + cnt) freq_x) + 0.5 cos((y + cnt) freq_y), over the stream's
 *         own size: .width, .height changed during RUN do not resize it. */
static void writer03_pattern(IMAGE *out, uint64_t cnt)
{
    uint32_t out_w    = out->md[0].size[0];
    uint32_t out_h    = out->md[0].size[1];
    float   *out_data = out->array.F;
    for (uint32_t y = 0; y < out_h; y++)
    {
        for (uint32_t x = 0; x < out_w; x++)
        {
            out_data[y * out_w + x] = 0.5 * sin((x + cnt) * freq_x) + 0.5 * cos((y + cnt) * freq_y);
        }
    }
}

/** @brief Width and height of at least 1. */
static errno_t writer03_validate(void)
{
    if (width < 1)
    {
        width = 1;
    }
    if (height < 1)
    {
        height = 1;
    }
    return RETURN_SUCCESS;
}

static errno_t writer03_compute(const MILK_RUNNABLE *self)
{
    IMGID outimg = stream_connect_create_2Df32(out_name, width, height);

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    {
        writer03_pattern(outimg.im, processinfo->loopcnt);
        processinfo_update_output_stream(processinfo, outimg.im, NULL);
        usleep(10000);
    }
    MILK_PROCINFO_END(self)

    return RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_example03_writer03 = {
    .kind    = MILK_RUNNABLE_FPS,
    .app     = { .fps_name    = "writer03",
                 .cmdkey      = "writer03",
                 .description = "example03: scrolling pattern writer" },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(writer03),
    .compute   = writer03_compute,
    .confcheck = writer03_validate,
};
EXPORT_FPSEXEC(milk, "example03-writer", runnable_example03_writer03);
