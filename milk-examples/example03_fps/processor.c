// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processor.c
 * @brief ROI processor: copies a square region of the input stream to the output stream.
 *
 * One MILK_RUNNABLE: CLI command ex03.processor03 and fpsexec milk-fpsexec-example03-processor.
 */

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"

static char     in_name[FUNCTION_PARAMETER_STRMAXLEN]  = "stream03";
static char     out_name[FUNCTION_PARAMETER_STRMAXLEN] = "stream03_proc";
static uint32_t roi_size                               = 50;
static uint32_t off_x                                  = 0;

#define PROCESSOR_PARAMS(X)                                                                   \
    X(".in_name", in_name, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_TRIGGER_STREAM, "input")      \
    X(".out_name", out_name, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT, "output")            \
    X(".roi_size", &roi_size, FPTYPE_UINT32, 1, FPFLAG_DEFAULT_INPUT, "ROI width and height") \
    X(".off_x", &off_x, FPTYPE_UINT32, 1, FPFLAG_DEFAULT_INPUT, "ROI x offset in the input")

MILK_PARAMS_DEFINE(processor03, PROCESSOR_PARAMS);


/** @brief out[y, x] = in[y, x + off_x], zero beyond the input. The sizes are the streams'
 *         own: .roi_size changed during RUN does not resize the output. */
static void processor03_roi(IMAGE *in, IMAGE *out)
{
    uint32_t in_w     = in->md[0].size[0];
    uint32_t in_h     = in->md[0].size[1];
    uint32_t out_w    = out->md[0].size[0];
    uint32_t out_h    = out->md[0].size[1];
    float   *in_data  = in->array.F;
    float   *out_data = out->array.F;

    for (uint32_t y = 0; y < out_h; y++)
    {
        for (uint32_t x = 0; x < out_w; x++)
        {
            out_data[y * out_w + x] =
                (y < in_h && x + off_x < in_w) ? in_data[y * in_w + x + off_x] : 0;
        }
    }
}

/** @brief roi_size of at least 1; clamps off_x and roi_size so that the ROI fits in the input
 *         width. */
static errno_t processor03_validate(void)
{
    if (roi_size < 1)
    {
        roi_size = 1;
    }
    IMAGE in;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(in_name, &in) != 0)
    {
        return RETURN_SUCCESS;
    }
    uint32_t width = in.md[0].size[0];
    if (off_x > width)
    {
        off_x = 0;
    }
    if (roi_size > width)
    {
        roi_size = width;
        off_x    = 0;
    }
    if (off_x + roi_size > width)
    {
        off_x = width - roi_size;
    }
    ImageStreamIO_closeIm(&in);
    return RETURN_SUCCESS;
}

static errno_t processor03_compute(const MILK_RUNNABLE *self)
{
    IMGID inimg = imgid_make_from_name(in_name);
    resolveIMGID(&inimg, ERRMODE_WARN, dcimg, dcnimg);
    if (inimg.ID == -1)
    {
        return RETURN_FAILURE;
    }
    if (inimg.im->md[0].datatype != _DATATYPE_FLOAT)
    {
        PRINT_ERROR("%s is not float32", in_name);
        return RETURN_FAILURE;
    }
    IMGID outimg = stream_connect_create_2Df32(out_name, roi_size, roi_size);

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    {
        processor03_roi(inimg.im, outimg.im);
        processinfo_update_output_stream(processinfo, outimg.im, inimg.im);
    }
    MILK_PROCINFO_END(self)

    return RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_example03_processor03 = {
    .kind    = MILK_RUNNABLE_FPS,
    .app     = { .fps_name         = "processor03",
                 .cmdkey           = "processor03",
                 .description      = "example03: ROI extraction",
                 .description_long = "Copies the [roi_size x roi_size] region of .in_name "
                                     "starting at column .off_x to .out_name, at each input "
                                     "frame. The configuration check clamps .off_x and "
                                     ".roi_size to the input width." },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(processor03),
    .compute   = processor03_compute,
    .confcheck = processor03_validate,
};
EXPORT_FPSEXEC(milk, "example03-processor", runnable_example03_processor03);
