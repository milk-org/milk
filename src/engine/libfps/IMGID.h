// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    IMGID.h
 * @brief   Image identifying structure
 *
 */

#ifndef IMGID_H
#define IMGID_H

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#include "ImageStreamIO/ImageStreamIO.h"
#include "fps_streamname_parse.h"
#include "fps_types.h"
#include "imgid_slice.h"
#include "milkDebugTools.h" // imageID

typedef const char *__restrict CONST_WORD;

#ifndef errno_t
typedef int errno_t;
#endif

#define IMGID_NB_KEYWO_MAX 50

/* Buffer for a full FPS parameter key, e.g.
 * "mfilt-00.inmval": FPS name (STRINGMAXLEN_FPS_NAME)
 * plus dotted keyword suffix
 * (FUNCTION_PARAMETER_KEYWORD_STRMAXLEN).
 * See fps_types.h for the component limits.
 */
#define IMGID_FPSKEYWORD_STRMAXLEN (STRINGMAXLEN_FPS_NAME + FUNCTION_PARAMETER_KEYWORD_STRMAXLEN)

#define IMGID_CONNECT_NOCHECK 0
#define IMGID_CONNECT_CHECK_FAIL 1
#define IMGID_CONNECT_CHECK_CREATE 2

#define IMGID_CONNECTED 0
#define IMGID_CREATED 1
#define IMGID_RECREATED 2

#define IMGID_SUCCESS IMGID_CONNECTED

#define IMGID_ERR_BADNAME 10
#define IMGID_ERR_ALLOCATION 11
#define IMGID_ERR_NOTFOUND 12
#define IMGID_ERR_MISMATCH 13


// Image identifier for internal use by milk
//
// This is the preferred format for handling images in milk as function arguments,
// providing additional information and context for the current process/application.
//
// When used with milk-CLI, the type avoids name-resolving imageID multiple times
// provides quick and convenient access to data and metadata pointers
// Pass this as argument to functions to have both input-by-ID (ID>-1)
// and input-by-name (ID=-1).
typedef struct
{
    imageID ID; // -1 if not resolved
    // If using an array of images (as done by milk-CLI) this is the index
    // of the image in the array.
    // If not using an array of images, ID=0 if the image is loaded in memory.

    // increments when image created, used to check if re-resolving needed
    int64_t createcnt;

    // used to resolve if needed
    char name[STRINGMAXLEN_IMAGE_NAME];

    // image content, data and metadata
    IMAGE *im;
    // md points at im.md
    IMAGE_METADATA *md;

    // METADATA TEMPLATE
    // Requested image params.
    // Used to create image or test if existing image matches.
    // These fields do not always match the image content.
    //
    IMAGE_METADATA *mdt;

    // Stream name modifier (from @X: prefix)
    // Parsed by imgid_make_from_name()
    char    stream_loc;         // 'L','S','F', or '\0'
    char    stream_must_exist;  // 1 if @E
    char    stream_must_new;    // 1 if @N
    uint8_t stream_datatype;    // _DATATYPE_* if @T...: specified, else 0
    char    stream_parse_error; // 1 if @X: prefix was invalid

    // Array slice parsed from name[...]
    IMGID_SLICE slice;

    // Materialized slice buffer
    IMAGE   *slice_im;        // NULL until first use
    uint64_t slice_last_cnt0; // source frame counter
    int      slice_shared;    // 1 if @S: requested

    // FPS parameter key that sourced this stream name.
    // Set by imgid_setfpskeyword(); empty if not from FPS.
    // Used by resolveIMGID to produce actionable errors.
    char fpskeyword[IMGID_FPSKEYWORD_STRMAXLEN];

} IMGID;


/** make blank IMGID
 *
 * All fields are uninitialized
 * Can be used for comparison
*/
static inline IMGID imgid_make()
{
    IMGID img;

    img.mdt = (IMAGE_METADATA *) malloc(sizeof(IMAGE_METADATA));

    // default values for image creation
    img.mdt->datatype = _DATATYPE_FLOAT;
    img.mdt->naxis    = 0;
    img.mdt->size[0]  = 0;
    img.mdt->size[1]  = 0;
    img.mdt->size[2]  = 0;
    img.mdt->shared   = 0;
    img.mdt->NBkw     = IMGID_NB_KEYWO_MAX;
    img.mdt->CBsize   = 0;

    img.ID        = -1;
    img.createcnt = 0;
    strncpy(img.mdt->name, "", STRINGMAXLEN_IMAGE_NAME - 1);
    img.im = NULL;
    img.md = NULL;

    img.stream_loc         = '\0';
    img.stream_must_exist  = 0;
    img.stream_must_new    = 0;
    img.stream_datatype    = 0;
    img.stream_parse_error = 0;

    memset(&img.slice, 0, sizeof(IMGID_SLICE));
    img.slice_im        = NULL;
    img.slice_last_cnt0 = 0;
    img.slice_shared    = 0;

    img.fpskeyword[0] = '\0';

    return img;
}

/**
 * @brief Release resources owned by an IMGID.
 *
 * Frees the metadata template (mdt) and any
 * materialized slice buffer. Does not unmap or
 * close the underlying shared-memory stream.
 *
 * @param img  IMGID whose owned allocations are freed
 */
static inline void imgid_free(IMGID *img)
{
    if (img->mdt != NULL)
    {
        free(img->mdt);
    }
    img->mdt = NULL;

    if (img->slice_im != NULL)
    {
        free(img->slice_im);
        img->slice_im = NULL;
    }
}


/** make IMGID from name
 *
 * Settings can be embedded in the image name
 * string for convenience.
 *
 * @X: prefix modifiers (parsed first):
 *   @S:im1     shared memory (default)
 *   @L:im1     local memory only
 *   @F:im1     load from ./conf/shmim.im1.fits
 *   @E:im1     must already exist
 *   @N:im1     must not exist
 *   @TF32:im1  datatype float32 (also TU8/TU16/TU32/TU64,
 *              TI8/TI16/TI32/TI64, TF16/TF32/TF64, TC64/TC128)
 *
 * Legacy > prefixes (deprecated, still supported):
 *   "tf64>im1"  datatype double
 *
 * The legacy "s>" prefix has been removed.
 * Use @S: instead (or omit -- shared is default).
*/
static inline IMGID imgid_make_from_name(CONST_WORD name)
{
    IMGID img = imgid_make();

    // default values for image creation
    img.mdt->datatype = _DATATYPE_FLOAT;
    img.mdt->naxis    = 2;
    img.mdt->size[0]  = 1;
    img.mdt->size[1]  = 1;
    img.mdt->shared   = 1; // shared by default
    img.mdt->NBkw     = IMGID_NB_KEYWO_MAX;
    img.mdt->CBsize   = 0;

    /* Parse @X: modifier prefix first */
    const char *effective_name = name;
    {
        FPS_STREAMNAME_PARSED sp = fps_streamname_parse(name);
        if (sp.error)
        {
            fprintf(stderr, "ERROR: invalid stream modifier prefix in \"%s\"\n", name);
            img.stream_parse_error = 1;
            img.name[0]            = '\0';
            img.ID                 = -1;
            img.createcnt          = -1;
            return img;
        }
        img.stream_loc        = sp.loc;
        img.stream_must_exist = sp.must_exist;
        img.stream_must_new   = sp.must_new;
        img.stream_datatype   = sp.datatype;
        effective_name        = sp.name;

        if (sp.loc == 'L')
        {
            img.mdt->shared = 0;
        }
        if (sp.datatype != 0)
        {
            img.mdt->datatype = sp.datatype;
        }
    }

    char *pch;
    char *pch1;

    char namestring[200];
    strncpy(namestring, effective_name, sizeof(namestring) - 1);
    namestring[sizeof(namestring) - 1] = '\0';

    pch1 = namestring;
    if (strlen(namestring) != 0)
    {
        char *saveptr = NULL;
        pch           = strtok_r(namestring, ">", &saveptr);
        while (pch != NULL)
        {
            pch1        = pch;
            uint8_t ldt = 0;

            if (strcmp(pch, "tui8") == 0)
            {
                ldt = _DATATYPE_UINT8;
            }
            else if (strcmp(pch, "tsi8") == 0)
            {
                ldt = _DATATYPE_INT8;
            }
            else if (strcmp(pch, "tui16") == 0)
            {
                ldt = _DATATYPE_UINT16;
            }
            else if (strcmp(pch, "tsi16") == 0)
            {
                ldt = _DATATYPE_INT16;
            }
            else if (strcmp(pch, "tui32") == 0)
            {
                ldt = _DATATYPE_UINT32;
            }
            else if (strcmp(pch, "tsi32") == 0)
            {
                ldt = _DATATYPE_INT32;
            }
            else if (strcmp(pch, "tui64") == 0)
            {
                ldt = _DATATYPE_UINT64;
            }
            else if (strcmp(pch, "tsi64") == 0)
            {
                ldt = _DATATYPE_INT64;
            }
            else if (strcmp(pch, "tf32") == 0)
            {
                ldt = _DATATYPE_FLOAT;
            }
            else if (strcmp(pch, "tf64") == 0)
            {
                ldt = _DATATYPE_DOUBLE;
            }

            if (ldt != 0)
            {
                static int legacy_warned = 0;
                if (!legacy_warned)
                {
                    fprintf(stderr,
                            "WARNING: legacy '%s>' stream prefix is deprecated; "
                            "use '@T...:' modifier instead\n",
                            pch);
                    legacy_warned = 1;
                }
                img.mdt->datatype   = ldt;
                img.stream_datatype = ldt;
            }

            pch = strtok_r(NULL, ">", &saveptr);
        }
    }

    img.ID        = -1;
    img.createcnt = -1;
    img.im        = NULL;
    img.md        = NULL;

    /* Parse bracket slice from the final name.
     * e.g. "im[0:19,10:29]" -> bare name "im"
     *   + slice {0:19, 10:29}.
     */
    {
        char bare[STRINGMAXLEN_IMAGE_NAME];
        char slicebuf[128];
        int  has_bracket =
            imgid_slice_split_name(pch1, bare, STRINGMAXLEN_IMAGE_NAME, slicebuf, sizeof(slicebuf));

        strncpy(img.name, bare, STRINGMAXLEN_IMAGE_NAME - 1);

        if (strchr(img.name, '/') != NULL)
        {
            fprintf(stderr, "ERROR: invalid image name \"%s\"\n", img.name);
            img.stream_parse_error = 1;
            img.name[0]            = '\0';
            img.ID                 = -1;
            img.createcnt          = -1;
            return img;
        }

        if (strncmp(img.name, "_tmpcalc", 8) == 0)
        {
            img.mdt->shared = 0;
            img.stream_loc  = 'L';
        }

        if (has_bracket)
        {
            img.slice = imgid_slice_parse(slicebuf);
        }
    }

    return img;
}


/**
 * @brief Tag an IMGID with its originating FPS key.
 *
 * When resolveIMGID fails, this key is printed in the
 * error message so the user knows which
 * milk-fps-set command to run.
 *
 * @param img      IMGID to tag
 * @param fpsname  FPS instance name (e.g. "mfilt-00")
 * @param key      Parameter suffix  (e.g. ".inmval")
 */
static inline void imgid_setfpskeyword(IMGID *img, const char *fpsname, const char *key)
{
    snprintf(img->fpskeyword, sizeof(img->fpskeyword), "%s%s", fpsname, key);
}


/**
 * @brief Create IMGID from a stream name and tag it
 *        with the FPS key that provided the name.
 *
 * Convenience wrapper combining imgid_make_from_name
 * and imgid_setfpskeyword.
 */
static inline IMGID imgid_make_from_fpskey(CONST_WORD name, const char *fpsname, const char *key)
{
    IMGID img = imgid_make_from_name(name);
    imgid_setfpskeyword(&img, fpsname, key);
    return img;
}


/**
 * @brief Create a 2D IMGID from a stream name and dimensions.
 *
 * Convenience wrapper: calls imgid_make_from_name() then
 * sets naxis=2 and the X/Y sizes in the metadata template.
 *
 * @param name   Stream name (may include @X: prefix modifiers)
 * @param xsize  Width in pixels
 * @param ysize  Height in pixels
 * @return Initialized IMGID with 2D template parameters
 */
static inline IMGID imgid_make_from_name_2D(CONST_WORD name, uint32_t xsize, uint32_t ysize)
{
    IMGID img        = imgid_make_from_name(name);
    img.mdt->naxis   = 2;
    img.mdt->size[0] = xsize;
    img.mdt->size[1] = ysize;

    return img;
}

/**
 * @brief Create a 3D IMGID from a stream name and dimensions.
 *
 * Convenience wrapper: calls imgid_make_from_name() then
 * sets naxis=3 and the X/Y/Z sizes in the metadata template.
 *
 * @param name   Stream name (may include @X: prefix modifiers)
 * @param xsize  Width in pixels
 * @param ysize  Height in pixels
 * @param zsize  Depth (number of slices)
 * @return Initialized IMGID with 3D template parameters
 */
static inline IMGID imgid_make_from_name_3D(CONST_WORD name,
                                            uint32_t   xsize,
                                            uint32_t   ysize,
                                            uint32_t   zsize)
{
    IMGID img        = imgid_make_from_name(name);
    img.mdt->naxis   = 3;
    img.mdt->size[0] = xsize;
    img.mdt->size[1] = ysize;
    img.mdt->size[2] = zsize;

    return img;
}


/**
 * @brief Copy metadata template parameters between IMGIDs.
 *
 * Copies datatype, shared flag, naxis, size[0..2], NBkw,
 * and CBsize from imgin->mdt to imgout->mdt.  Does not
 * copy the image pointer, ID, name, or createcnt.
 *
 * @param imgin   Source IMGID to copy template from
 * @param imgout  Destination IMGID to receive template
 */
static inline void imgid_copy(IMGID *imgin, IMGID *imgout)
{
    imgout->mdt->datatype = imgin->mdt->datatype;
    imgout->mdt->shared   = imgin->mdt->shared;

    imgout->mdt->naxis = imgin->mdt->naxis;

    imgout->mdt->size[0] = imgin->mdt->size[0];
    imgout->mdt->size[1] = imgin->mdt->size[1];
    imgout->mdt->size[2] = imgin->mdt->size[2];

    imgout->mdt->NBkw   = imgin->mdt->NBkw;
    imgout->mdt->CBsize = imgin->mdt->CBsize;
}


/**
 * @brief Sync IMGID metadata template from the live image.
 *
 * Copies datatype, naxis, size[0..2], shared, NBkw, and
 * CBsize from img->md (the live IMAGE_METADATA) into
 * img->mdt (the template).  Call this after connecting
 * to an existing stream so the template reflects reality.
 *
 * @param img  IMGID whose template is updated from img->md
 */
static inline void imgid_update_creationparams(IMGID *img)
{
    img->mdt->datatype = img->md->datatype;
    img->mdt->naxis    = img->md->naxis;
    for (int ii = 0; ii < 3; ++ii)
    {
        img->mdt->size[ii] = img->md->size[ii];
    }
    img->mdt->shared = img->md->shared;
    img->mdt->NBkw   = img->md->NBkw;
    img->mdt->CBsize = img->md->CBsize;
}


/**
 * @brief Bitwise comparison of two IMAGE_METADATA structs.
 *
 * Compares datatype, naxis, size[0..2], shared, NBkw,
 * and CBsize.  Each mismatch sets a distinct bit in the
 * return value (bit 0 = datatype, bit 1 = naxis, etc.),
 * so callers can inspect which fields differ.
 *
 * @param md1  First metadata
 * @param md2  Second metadata
 * @return 0 if all fields match; bitmask of differences
 */
static inline uint64_t imgid_mdcompare(IMAGE_METADATA *md1, IMAGE_METADATA *md2)
{
    uint64_t diff = 0;

    if (md1->datatype != md2->datatype)
    {
        diff |= (1ULL << 0);
    }
    if (md1->naxis != md2->naxis)
    {
        diff |= (1ULL << 1);
    }
    if (md1->size[0] != md2->size[0])
    {
        diff |= (1ULL << 2);
    }
    if (md1->size[1] != md2->size[1])
    {
        diff |= (1ULL << 3);
    }
    if (md1->size[2] != md2->size[2])
    {
        diff |= (1ULL << 4);
    }
    if (md1->shared != md2->shared)
    {
        diff |= (1ULL << 5);
    }
    if (md1->NBkw != md2->NBkw)
    {
        diff |= (1ULL << 6);
    }
    if (md1->CBsize != md2->CBsize)
    {
        diff |= (1ULL << 7);
    }

    return diff;
}


/**
 * @brief Check if img complies to imgtemplate
 *
 */
static inline uint64_t imgid_compare(IMGID img, IMGID imgtemplate)
{
    int compErr = 0;

    if (imgtemplate.mdt->datatype != _DATATYPE_UNINITIALIZED)
    {
        printf("Checking datatype       ");
        if (imgtemplate.mdt->datatype != img.mdt->datatype)
        {
            printf("%d %d", imgtemplate.mdt->datatype, img.mdt->datatype);
            printf("  -> FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if ((int8_t) imgtemplate.mdt->naxis != -1)
    {
        printf("Checking naxis  %d %d    ", imgtemplate.mdt->naxis, img.mdt->naxis);
        if (imgtemplate.mdt->naxis != img.mdt->naxis)
        {
            printf("  -> FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.mdt->size[0] != 0)
    {
        printf("Checking size[0]        ");
        if (imgtemplate.mdt->size[0] != img.mdt->size[0])
        {
            printf(" %d %d", imgtemplate.mdt->size[0], img.mdt->size[0]);
            printf("  -> FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.mdt->size[1] != 0)
    {
        printf("Checking size[1]        ");
        if (imgtemplate.mdt->size[1] != img.mdt->size[1])
        {
            printf(" %d %d", imgtemplate.mdt->size[1], img.mdt->size[1]);
            printf("  -> FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.mdt->size[2] != 0)
    {
        printf("Checking size[2]        ");
        if (imgtemplate.mdt->size[2] != img.mdt->size[2])
        {
            printf(" %d %d", imgtemplate.mdt->size[2], img.mdt->size[2]);
            printf("  -> FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    printf("Checking NBkw           ");
    if (imgtemplate.mdt->NBkw > img.mdt->NBkw)
    {
        printf("FAIL\n");
        printf("   %4u  %s\n", imgtemplate.mdt->NBkw, imgtemplate.name);
        printf("   %4u  %s\n", img.mdt->NBkw, img.name);
        compErr++;
    }
    else
    {
        printf("PASS\n");
    }


    return compErr;
}


/**
 * @brief Check if img complies to imgtemplate
 *
 */
static inline uint64_t imgid_compare_md(IMGID img, IMGID imgtemplate)
{
    int compErr = 0;

    printf("COMPARING %s %s\n", img.name, imgtemplate.name);

    if (imgtemplate.md->datatype != _DATATYPE_UNINITIALIZED)
    {
        printf("Checking md->datatype       ");
        if (imgtemplate.md->datatype != img.md->datatype)
        {
            printf("FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.md->naxis != 0)
    {
        printf("Checking md->naxis  %d %d    ", imgtemplate.md->naxis, img.md->naxis);
        if (imgtemplate.md->naxis != img.md->naxis)
        {
            printf("FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.md->size[0] != 0)
    {
        printf("Checking md->size[0]        ");
        if (imgtemplate.md->size[0] != img.md->size[0])
        {
            printf("FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.md->size[1] != 0)
    {
        printf("Checking md->size[1]        ");
        if (imgtemplate.md->size[1] != img.md->size[1])
        {
            printf("FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    if (imgtemplate.md->size[2] != 0)
    {
        printf("Checking md->size[2]        ");
        if (imgtemplate.md->size[2] != img.md->size[2])
        {
            printf("FAIL\n");
            compErr++;
        }
        else
        {
            printf("PASS\n");
        }
    }

    printf("Checking NBkw           ");
    if (imgtemplate.md->NBkw != img.md->NBkw)
    {
        printf("FAIL\n");
        printf("   %4u  %s\n", imgtemplate.md->NBkw, imgtemplate.md->name);
        printf("   %4u  %s\n", img.md->NBkw, img.md->name);
        printf("    template : %u\n", imgtemplate.md->NBkw);
        printf("    dest     : %u\n", img.md->NBkw);
        compErr++;
    }
    else
    {
        printf("PASS\n");
    }

    return compErr;
}


/**
 * @brief Create a shared-memory image from IMGID template.
 *
 * Calls ImageStreamIO_createIm() using the parameters
 * stored in img->mdt (name, naxis, size, datatype,
 * shared, NBkw, CBsize).  After creation, img->md is
 * updated to point to the new image's metadata and
 * img->createcnt is incremented.
 *
 * @param img  IMGID with im allocated and mdt populated
 */
static inline errno_t imgid_mkimage(IMGID *img)
{
    if (img->stream_parse_error || img->name[0] == '\0' || strchr(img->name, '/') != NULL)
    {
        return IMAGESTREAMIO_INVALIDARG;
    }
    if (img->stream_loc == 'L' || strncmp(img->name, "_tmpcalc", 8) == 0)
    {
        img->mdt->shared = 0;
    }
    else if (img->stream_loc == 'S')
    {
        img->mdt->shared = 1;
    }
    errno_t ret = ImageStreamIO_createIm(img->im, img->name, img->mdt->naxis, img->mdt->size,
                                         img->mdt->datatype, img->mdt->shared, img->mdt->NBkw,
                                         img->mdt->CBsize);
    img->md     = img->im->md;
    img->createcnt++;
    return ret;
}


/**
 * @brief Return a human-readable string for an IMGID status code.
 *
 * Maps IMGID_CONNECTED, IMGID_CREATED, IMGID_RECREATED,
 * and IMGID_ERR_* codes to descriptive labels for
 * diagnostic output.
 *
 * @param err  IMGID status/error code
 * @return Static string describing the code
 */
static inline const char *imgid_strerror(errno_t err)
{
    switch (err)
    {
    case IMGID_CONNECTED:
        return "CONNECTED";
    case IMGID_CREATED:
        return "CREATED";
    case IMGID_RECREATED:
        return "RECREATED";
    case IMGID_ERR_BADNAME:
        return "ERR_BADNAME";
    case IMGID_ERR_ALLOCATION:
        return "ERR_ALLOCATION";
    case IMGID_ERR_NOTFOUND:
        return "ERR_NOTFOUND";
    case IMGID_ERR_MISMATCH:
        return "ERR_MISMATCH";
    default:
        return "UNKNOWN_ERROR";
    }
}


/**
 * @brief Connect to a shared-memory stream, optionally
 *        validating or (re-)creating it.
 *
 * Attempts to open the stream named img->name via
 * ImageStreamIO.  Behavior depends on FLAG:
 *
 * - IMGID_CONNECT_NOCHECK: connect without validation.
 * - IMGID_CONNECT_CHECK_FAIL: connect and fail if the
 *   stream's parameters mismatch the IMGID template.
 * - IMGID_CONNECT_CHECK_CREATE: connect if matching,
 *   otherwise (re-)create the stream from the template.
 *
 * On success, img->im, img->md, and img->ID are set.
 *
 * @param img   IMGID with name and mdt template populated
 * @param FLAG  Connection mode (IMGID_CONNECT_*)
 * @return IMGID_CONNECTED, IMGID_CREATED, IMGID_RECREATED,
 *         or an IMGID_ERR_* code
 */
static inline errno_t imgid_connect(IMGID *img, int FLAG)
{
    printf("img template size:\n");
    printf("  naxes    = %d\n", img->mdt->naxis);
    printf("  datatype = %d\n", img->mdt->datatype);
    printf("  size[0]  = %d\n", img->mdt->size[0]);
    printf("  size[1]  = %d\n", img->mdt->size[1]);
    printf("  size[2]  = %d\n", img->mdt->size[2]);
    printf("  NBkw     = %d\n", img->mdt->NBkw);
    printf("  CBsize   = %d\n", img->mdt->CBsize);
    printf("  shared   = %d\n", img->mdt->shared);
    printf("  name     = %s\n", img->mdt->name);


    IMGID   img_connected = { 0 }; // Local variable to hold the connected image
    IMAGE  *image         = NULL;
    int     success       = 0;
    errno_t retcode       = IMGID_SUCCESS;

    img_connected.ID = -1;

    if (img->stream_parse_error || strlen(img->name) == 0 || strchr(img->name, '/') != NULL)
    {
        retcode = IMGID_ERR_BADNAME;
        goto imgid_connect_report;
    }

    image = (IMAGE *) malloc(sizeof(IMAGE));
    if (image == NULL)
    {
        retcode = IMGID_ERR_ALLOCATION;
        goto imgid_connect_report;
    }

    if (ImageStreamIO_read_sharedmem_image_toIMAGE(img->name, image) == IMAGESTREAMIO_SUCCESS)
    {
        success = 1;
    }
    else
    {
        if (FLAG == IMGID_CONNECT_CHECK_CREATE)
        {
            success = 0;
        }
        else
        {
            free(image);
            img->ID = -1; // Propagate failure
            retcode = IMGID_ERR_NOTFOUND;
            goto imgid_connect_report;
        }
    }

    if (success)
    {
        // We have an image connected.
        img_connected.im = image;
        img_connected.md = image->md;
        strncpy(img_connected.name, img->name, sizeof(img_connected.name) - 1);
        img_connected.name[sizeof(img_connected.name) - 1] = '\0';
        img_connected.ID                                   = 0;

        // Now check if it matches the template 'img' if FLAG is set
        if (FLAG == IMGID_CONNECT_CHECK_FAIL || FLAG == IMGID_CONNECT_CHECK_CREATE)
        {
            // Compare img_connected with img (template)
            // img is the template here.

            uint64_t diff = imgid_compare(img_connected, *img);

            if (diff == 0)
            {
                // Match!
                // Copy connection info to *img
                img->im = img_connected.im;
                img->md = img_connected.md;
                strncpy(img->name, img_connected.name, sizeof(img->name) - 1);
                img->name[sizeof(img->name) - 1] = '\0';
                img->ID                          = 0;
                // Update creation params from what we found
                imgid_update_creationparams(img);
                retcode = IMGID_CONNECTED;
                goto imgid_connect_report;
            }
            else
            {
                // Mismatch
                if (FLAG == IMGID_CONNECT_CHECK_FAIL)
                {
                    printf("Image format mismatch\n");
                    free(image);
                    img->ID = -1;
                    retcode = IMGID_ERR_MISMATCH;
                    goto imgid_connect_report;
                }
                if (FLAG == IMGID_CONNECT_CHECK_CREATE)
                {
                    // Re-create
                    // First free the memory of the image we connected to (but shouldn't close it, just free wrapper)
                    free(image);

                    // Create new one using `img` params.

                    // Allocate new IMAGE for it?
                    img->im = (IMAGE *) malloc(sizeof(IMAGE));
                    if (img->im == NULL)
                    {
                        img->ID = -1;
                        retcode = IMGID_ERR_ALLOCATION;
                        goto imgid_connect_report;
                    }
                    img->mdt->shared = 1; // Enforce shared for connect
                    imgid_mkimage(img);

                    if (img->createcnt > 0)
                    {
                        img->ID = 0;
                        retcode = IMGID_RECREATED;
                        goto imgid_connect_report;
                    }
                    else
                    {
                        free(img->im);
                        img->ID = -1;
                        retcode = IMGID_ERR_ALLOCATION;
                        goto imgid_connect_report;
                    }
                }
            }
        }
        else
        {
            // No check, just copy info
            img->im = img_connected.im;
            img->md = img_connected.md;
            strncpy(img->name, img_connected.name, sizeof(img->name) - 1);
            img->name[sizeof(img->name) - 1] = '\0';
            img->ID                          = 0;
            // Update creation params from what we found
            imgid_update_creationparams(img);
            retcode = IMGID_CONNECTED;
            goto imgid_connect_report;
        }
    }
    else
    {
        // Read failed (does not exist?)
        if (FLAG == IMGID_CONNECT_CHECK_CREATE)
        {
            // Create it
            img->im          = image; // use the allocated struct
            img->mdt->shared = 1;
            imgid_mkimage(img);
            img->ID = 0;
            retcode = IMGID_CREATED;
            goto imgid_connect_report;
        }
        free(image);
        img->ID = -1;
        retcode = IMGID_ERR_NOTFOUND;
        goto imgid_connect_report;
    }

imgid_connect_report:
    printf("imgid_connect: image %-32s status %s\n", img->name, imgid_strerror(retcode));
    return retcode;
}


/**
 * @brief Connect to a 2D float32 stream, creating it if needed.
 *
 * Sets the IMGID template to a 2D float32 shared stream
 * with the specified dimensions, then calls imgid_connect()
 * with IMGID_CONNECT_CHECK_CREATE.
 *
 * @param img    IMGID with name already set
 * @param xsize  Width in pixels
 * @param ysize  Height in pixels
 */
static inline void imgid_connect_create_2Df32(IMGID *img, uint32_t xsize, uint32_t ysize)
{
    img->mdt->datatype = _DATATYPE_FLOAT;
    img->mdt->naxis    = 2;
    img->mdt->size[0]  = xsize;
    img->mdt->size[1]  = ysize;
    img->mdt->shared   = 1;
    img->mdt->NBkw     = IMGID_NB_KEYWO_MAX;
    img->mdt->CBsize   = 0;
    imgid_connect(img, IMGID_CONNECT_CHECK_CREATE);
}

/**
 * @brief Connect to a 3D float32 stream, creating it if needed.
 *
 * Sets the IMGID template to a 3D float32 shared stream
 * with the specified dimensions, then calls imgid_connect()
 * with IMGID_CONNECT_CHECK_CREATE.
 *
 * @param img    IMGID with name already set
 * @param xsize  Width in pixels
 * @param ysize  Height in pixels
 * @param zsize  Depth (number of slices)
 */
static inline void imgid_connect_create_3Df32(IMGID   *img,
                                              uint32_t xsize,
                                              uint32_t ysize,
                                              uint32_t zsize)
{
    img->mdt->datatype = _DATATYPE_FLOAT;
    img->mdt->naxis    = 3;
    img->mdt->size[0]  = xsize;
    img->mdt->size[1]  = ysize;
    img->mdt->size[2]  = zsize;
    img->mdt->shared   = 1;
    img->mdt->NBkw     = IMGID_NB_KEYWO_MAX;
    img->mdt->CBsize   = 0;
    imgid_connect(img, IMGID_CONNECT_CHECK_CREATE);
}


#endif
