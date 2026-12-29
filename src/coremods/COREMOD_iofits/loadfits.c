// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    loadfits.c
 * @brief   load FITS format files
 */

// MILK_CMAKE_MANDATE_CFITSIO

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "milk_runnable.h"
#include "computeunit.h"
#include "loadfits.h"

#include "COREMOD_iofits_common.h"
#include "COREMOD_memory/COREMOD_memory.h"

#include "check_fitsio_status.h"
#include "data_type_code.h"

#include "COREMOD_memory/image_keyword.h"
extern COREMOD_IOFITS_DATA COREMOD_iofits_data;

// ==========================================
// FPS V2
// ==========================================

// CLI function arguments and parameters
static char    infilename[FUNCTION_PARAMETER_STRMAXLEN] = "";
static char    outimname[FUNCTION_PARAMETER_STRMAXLEN]  = "";
static int64_t FITSIOerrmode                            = 2;

#define FPS_PARAMS(X)                                                                            \
    X(".infname", &infilename, FPTYPE_FILENAME, 1, FPFLAG_DEFAULT_INPUT, "input file")           \
    X(".outimname", &outimname, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT, "output image name") \
    X(".errmode", &FITSIOerrmode, FPTYPE_INT64, 1, FPFLAG_DEFAULT_INPUT,                         \
      "FITSIO errors mode (0:ignore) (1:warning) (2:error) (3:exit)")

MILK_PARAMS_DEFINE(loadfits, FPS_PARAMS);


/// errmode values :
/// LOADFITS_ERRMODE_IGNORE  (0) print warning, do not show error messages, continue
/// LOADFITS_ERRMODE_WARNING (1) print error, continue
/// LOADFITS_ERRMODE_ERROR   (2) return error
/// LOADFITS_ERRMODE_EXIT    (3) exit program at error

/**
 * @brief Create imgout (from imgout->mdt) in the dcimg table, so that it can be found by name.
 *
 * @return RETURN_SUCCESS, or RETURN_FAILURE if the image could not be created
 */
static errno_t loadfits_mkimage(IMGID *imgout)
{
    if (create_image_ID_IMGID(imgout) != RETURN_SUCCESS)
    {
        PRINT_ERROR("cannot create image %s", imgout->name);
        return RETURN_FAILURE;
    }
    imgout->im        = &dcimg[imgout->ID];
    imgout->md        = imgout->im->md;
    imgout->createcnt = imgout->im->createcnt;
    return RETURN_SUCCESS;
}

/**
 * @brief Load a FITS file and return an IMGID.
 *
 * Reads a FITS file from disk into the image array
 * and returns the IMGID handle.
 */
errno_t load_fits_IMGID(const char *__restrict file_name, IMGID *imgout, int errmode)
{
    DEBUG_TRACE_FSTART();

    fitsfile *fptr = NULL; /* pointer to the FITS file; defined in fitsio.h */
    int       anynul;      /* nulval NULL: no null checking (NaN pixels stay NaN) */

    uint32_t naxes[3];

    double         bscale;
    double         bzero;
    unsigned char *barray = NULL;
    long          *larray = NULL;

    anynul = 0;
    bscale = 1;
    bzero  = 0;

    naxes[0] = 0;
    naxes[1] = 0;
    naxes[2] = 0;

    DEBUG_TRACEPOINT("FARG \"%s\" %s %d", file_name, imgout->name, errmode);

    {
        // Open fitsio file pointer
        // tyr 3 consecutive times and then give up if not successful
        int fileOK = 0;
        int NBtry  = 3;
        for (int tr = 0; tr < NBtry; tr++)
        {
            if (fileOK == 0)
            {
                int status = 0;
                fits_open_image(&fptr, file_name, READONLY, &status);
                if (status == END_OF_FILE)
                {
                    status = 0;
                    fits_open_file(&fptr, file_name, READONLY, &status);
                }

                if (status != 0)
                {
                    if (errmode > 0)
                    {
                        printf("attempt # %d failed\n", tr);
                    }

                    //void fits_get_errstatus(int status, char *err_text)
                    if (status != 0)
                    {
                        if (errmode > 1)
                        {
                            if (tr == NBtry - 1)
                            {
                                FITSIO_CHECK_ERROR(status, errmode,
                                                   "can't load %s "
                                                   "(tried %d times)",
                                                   file_name, NBtry);
                            }
                        }
                        if (tr != NBtry - 1) // don't wait on last try
                        {
                            usleep(10000);
                        }
                    }

                    imgout->ID = -1;
                }
                else
                {
                    fileOK = 1;
                }
            }
        }

        //printf("fileOK = %d\n", fileOK);

        if (fileOK == 0)
        {
            // if image not loaded, set output identifier to -1
            imgout->ID = -1;

            if (errmode == 0)
            {
                DEBUG_TRACE_FEXIT();
                return RETURN_SUCCESS;
            }

            if (errmode == 1)
            {
                PRINT_WARNING("Image \"%s\" could not be loaded from file \"%s\"", imgout->name,
                              file_name);
                DEBUG_TRACE_FEXIT();
                return RETURN_SUCCESS;
            }

            if (errmode == 2)
            {
                FUNC_RETURN_FAILURE("Image \"%s\" could not be loaded from file \"%s\"",
                                    imgout->name, file_name);
            }

            if (errmode == 3)
            {
                abort();
            }
            DEBUG_TRACE_FEXIT();
            return -1;
        }
    }

    DEBUG_TRACEPOINT("File %s open", file_name);

    long fpixel = 1;
    long naxis  = 0;
    long nelements;

    // Keywords
    int nbFITSkeys = 0;

    {
        int status = 0;
        fits_get_hdrspace(fptr, &nbFITSkeys, NULL, &status);
        FITSIO_CHECK_ERROR(status, errmode, "fits_get_hdrspace error on %s", file_name);
    }

    int bitpix = 0;
    {
        int  status     = 0;
        int  naxis_i    = 0;
        long naxes_l[3] = { 0, 0, 0 };

        fits_get_img_param(fptr, 3, &bitpix, &naxis_i, naxes_l, &status);
        FITSIO_CHECK_ERROR(status, errmode, "fits_get_img_param error on %s", file_name);
        naxis = naxis_i;
        for (int ax_idx = 0; ax_idx < naxis_i && ax_idx < 3; ax_idx++)
        {
            naxes[ax_idx] = (uint32_t) naxes_l[ax_idx];
        }
        DEBUG_TRACEPOINT("naxis = %ld", naxis);
    }
    {
        int status = 0;
        fits_read_key(fptr, TDOUBLE, "BSCALE", &bscale, NULL, &status);
        if (status != 0)
        {
            bscale = 1.0;
        }
    }

    {
        int status = 0;
        fits_read_key(fptr, TDOUBLE, "BZERO", &bzero, NULL, &status);
        if (status != 0)
        {
            bzero = 0.0;
        }
    }

    {
        int status = 0;
        fits_set_bscale(fptr, bscale, bzero, &status);
        FITSIO_CHECK_ERROR(status, errmode, "bscale set error");
    }

    nelements = 1;
    for (long i = 0; i < naxis; i++)
    {
        nelements *= naxes[i];
    }

    /* bitpix = -32  TFLOAT */
    if (bitpix == -32)
    {
        imgout->mdt->naxis = naxis;
        for (long i = 0; i < naxis; i++)
        {
            imgout->mdt->size[i] = naxes[i];
        }
        imgout->mdt->datatype = _DATATYPE_FLOAT;
        imgout->mdt->shared   = dcshareddft;
        imgout->mdt->NBkw     = NB_KEYWNODE_MAX;
        if (loadfits_mkimage(imgout) != RETURN_SUCCESS)
        {
            return RETURN_FAILURE;
        }

        {
            int status = 0;
            fits_read_img(fptr, data_type_code(bitpix), fpixel, nelements, NULL,
                          imgout->im->array.F, &anynul, &status);
            FITSIO_CHECK_ERROR(status, errmode, "fits_read_img bitpix=%d", bitpix);
        }
    }

    /* bitpix = -64  TDOUBLE */
    if (bitpix == -64)
    {
        imgout->mdt->naxis = naxis;
        for (long i = 0; i < naxis; i++)
        {
            imgout->mdt->size[i] = naxes[i];
        }
        imgout->mdt->datatype = _DATATYPE_DOUBLE;
        imgout->mdt->shared   = dcshareddft;
        imgout->mdt->NBkw     = NB_KEYWNODE_MAX;
        if (loadfits_mkimage(imgout) != RETURN_SUCCESS)
        {
            return RETURN_FAILURE;
        }

        {
            int status = 0;
            fits_read_img(fptr, data_type_code(bitpix), fpixel, nelements, NULL,
                          imgout->im->array.D, &anynul, &status);
            FITSIO_CHECK_ERROR(status, errmode, "fits_read_img bitpix=%d", bitpix);
        }
    }

    /* bitpix = 16   TSHORT */
    if (bitpix == 16)
    {
        imgout->mdt->naxis = naxis;
        for (long i = 0; i < naxis; i++)
        {
            imgout->mdt->size[i] = naxes[i];
        }
        imgout->mdt->datatype = _DATATYPE_UINT16;
        imgout->mdt->shared   = dcshareddft;
        imgout->mdt->NBkw     = NB_KEYWNODE_MAX;
        if (loadfits_mkimage(imgout) != RETURN_SUCCESS)
        {
            return RETURN_FAILURE;
        }

        {
            int status = 0;
            fits_read_img(fptr, 20, fpixel, nelements, NULL, imgout->im->array.UI16, &anynul,
                          &status);
            FITSIO_CHECK_ERROR(status, errmode, "fits_read_img bitpix=%d", bitpix);
        }
    }

    /* bitpix = 32   TLONG */
    if (bitpix == 32)
    {
        imgout->mdt->naxis = naxis;
        for (long i = 0; i < naxis; i++)
        {
            imgout->mdt->size[i] = naxes[i];
        }
        imgout->mdt->datatype = _DATATYPE_INT32;
        imgout->mdt->shared   = dcshareddft;
        imgout->mdt->NBkw     = NB_KEYWNODE_MAX;
        if (loadfits_mkimage(imgout) != RETURN_SUCCESS)
        {
            return RETURN_FAILURE;
        }

        larray = (long *) malloc(sizeof(long) * nelements);
        if (larray == NULL)
        {
            PRINT_ERROR("malloc error");
            return RETURN_FAILURE;
        }
        {
            int status = 0;
            fits_read_img(fptr, data_type_code(bitpix), fpixel, nelements, NULL, larray, &anynul,
                          &status);
            FITSIO_CHECK_ERROR(status, errmode, "fits_read_img bitpix=%d", bitpix);
        }

        bzero = 0.0;
        for (uint_fast64_t ii = 0; ii < (uint_fast64_t) nelements; ii++)
        {
            imgout->im->array.SI32[ii] = larray[ii] * bscale + bzero;
        }
        free(larray);
        larray = NULL;
    }

    /* bitpix = 64   TLONG  */
    if (bitpix == 64)
    {
        imgout->mdt->naxis = naxis;
        for (long i = 0; i < naxis; i++)
        {
            imgout->mdt->size[i] = naxes[i];
        }
        imgout->mdt->datatype = _DATATYPE_INT64;
        imgout->mdt->shared   = dcshareddft;
        imgout->mdt->NBkw     = NB_KEYWNODE_MAX;
        if (loadfits_mkimage(imgout) != RETURN_SUCCESS)
        {
            return RETURN_FAILURE;
        }

        larray = (long *) malloc(sizeof(long) * nelements);
        if (larray == NULL)
        {
            PRINT_ERROR("malloc error");
            abort();
        }

        {
            int status = 0;
            fits_read_img(fptr, data_type_code(bitpix), fpixel, nelements, NULL, larray, &anynul,
                          &status);
            FITSIO_CHECK_ERROR(status, errmode, "fits_read_img bitpix=%d", bitpix);
        }

        bzero = 0.0;
        for (uint_fast64_t ii = 0; ii < (uint_fast64_t) nelements; ii++)
        {
            imgout->im->array.SI64[ii] = larray[ii] * bscale + bzero;
        }
        free(larray);
        larray = NULL;
    }

    /* bitpix = 8   TBYTE */
    if (bitpix == 8)
    {
        imgout->mdt->naxis = naxis;
        for (long i = 0; i < naxis; i++)
        {
            imgout->mdt->size[i] = naxes[i];
        }
        imgout->mdt->datatype = _DATATYPE_FLOAT;
        imgout->mdt->shared   = dcshareddft;
        imgout->mdt->NBkw     = NB_KEYWNODE_MAX;
        if (loadfits_mkimage(imgout) != RETURN_SUCCESS)
        {
            return RETURN_FAILURE;
        }

        barray = (unsigned char *) malloc(sizeof(unsigned char) * naxes[1] * naxes[0]);
        if (barray == NULL)
        {
            PRINT_ERROR("malloc error");
            return RETURN_FAILURE;
        }

        {
            int status = 0;
            fits_read_img(fptr, data_type_code(bitpix), fpixel, nelements, NULL, barray, &anynul,
                          &status);
            FITSIO_CHECK_ERROR(status, errmode, "fits_read_img bitpix=%d", bitpix);
        }

        for (uint_fast64_t ii = 0; ii < (uint_fast64_t) nelements; ii++)
        {
            imgout->im->array.F[ii] = (1.0 * barray[ii] * bscale + bzero);
        }
        free(barray);
        barray = NULL;
    }

    // keywords to ignore (including CFITSIO tile-compressed BINTABLE structural keywords)
    const char *keywordignore[] = { "BITPIX",   "NAXIS",   "SIMPLE",  "EXTEND",   "COMMENT",
                                    "HISTORY",  "DATE",    "NAXIS1",  "NAXIS2",   "NAXIS3",
                                    "NAXIS4",   "BSCALE",  "BZERO",   "XTENSION", "PCOUNT",
                                    "GCOUNT",   "TFIELDS", "THEAP",   "ZIMAGE",   "ZCMPTYPE",
                                    "ZBITPIX",  "ZSIMPLE", "ZEXTEND", "ZQUANTIZ", "ZDITHER0",
                                    "ZBLANK",   "ZSCALE",  "ZZERO",   "ZHECKSUM", "ZDATASUM",
                                    "CHECKSUM", "DATASUM", NULL };
    long        kwslot          = 0;
    long        nbkw = (imgout->im != NULL && imgout->im->kw != NULL && imgout->im->md != NULL)
                           ? (long) imgout->im->md[0].NBkw
                           : 0;
    for (int kwnum = 0; kwnum < nbFITSkeys; kwnum++)
    {
        char keyname[9];
        char kwvaluestr[21];
        char kwcomment[81];
        {
            int status = 0;
            fits_read_keyn(fptr, kwnum + 1, keyname, kwvaluestr, kwcomment, &status);
        }

        int kwignore = 0;
        if (strncmp(keyname, "TTYPE", 5) == 0 || strncmp(keyname, "TFORM", 5) == 0 ||
            strncmp(keyname, "ZTILE", 5) == 0 || strncmp(keyname, "ZNAXIS", 6) == 0 ||
            strncmp(keyname, "ZNAME", 5) == 0 || strncmp(keyname, "ZVAL", 4) == 0)
        {
            kwignore = 1;
        }
        for (int ki = 0; !kwignore && keywordignore[ki] != NULL; ki++)
        {
            if (strcmp(keywordignore[ki], keyname) == 0)
            {
                kwignore = 1;
            }
        }

        if ((kwignore == 0) && (strlen(kwvaluestr) > 0) && (kwslot < nbkw))
        {
            while (kwslot < nbkw && imgout->im->kw[kwslot].type != 'N')
            {
                kwslot++;
            }
            if (kwslot >= nbkw)
            {
                break;
            }

            IMAGE_KEYWORD *dstkw = &imgout->im->kw[kwslot];
            snprintf(dstkw->name, KEYWORD_MAX_STRING, "%s", keyname);
            snprintf(dstkw->comment, KEYWORD_MAX_COMMENT, "%s", kwcomment);

            char *tailstr   = NULL;
            long  kwlongval = strtol(kwvaluestr, &tailstr, 10);
            if (tailstr != kwvaluestr && *tailstr == '\0')
            {
                dstkw->type       = 'L';
                dstkw->value.numl = kwlongval;
            }
            else
            {
                double kwdoubleval = strtod(kwvaluestr, &tailstr);
                if (tailstr != kwvaluestr && *tailstr == '\0')
                {
                    dstkw->type       = 'D';
                    dstkw->value.numf = kwdoubleval;
                }
                else
                {
                    size_t vlen = strlen(kwvaluestr);
                    if (vlen >= 2 && kwvaluestr[0] == '\'' && kwvaluestr[vlen - 1] == '\'')
                    {
                        kwvaluestr[vlen - 1] = '\0';
                        snprintf(dstkw->value.valstr, KEYWORD_MAX_STRING, "%s", kwvaluestr + 1);
                    }
                    else
                    {
                        snprintf(dstkw->value.valstr, KEYWORD_MAX_STRING, "%s", kwvaluestr);
                    }
                    dstkw->type = 'S';
                }
            }
            kwslot++;
        }
    }

    {
        int status = 0;
        fits_close_file(fptr, &status);
        FITSIO_CHECK_ERROR(status, errmode, "fits_close_file error in image %s", file_name);
    }

    DEBUG_TRACEPOINT("FOUT IDout %ld", imgout->ID);

    DEBUG_TRACE_FEXIT();
    return RETURN_SUCCESS;
}

/**
 * load_fits_into_table() - load_fits_IMGID() and add the image to the image table (replacing an image of the
 * same name). load_fits_IMGID() alone leaves it out of the table, for callers that own the image.
 */
static errno_t load_fits_into_table(const char *file_name, IMGID *imgout, int errmode)
{
    delete_image_ID(imgout->name, DELETE_IMAGE_ERRMODE_IGNORE);
    errno_t retval = load_fits_IMGID(file_name, imgout, errmode);
    if (retval == RETURN_SUCCESS && imgout->im != NULL && imgout->md != NULL && imgout->ID == -1)
    {
        RegisterIMGID(imgout, dcimg, dcnimg);
    }
    return retval;
}

/**
 * @brief Load a FITS file into the image array.
 *
 * Legacy interface returning an imageID integer.
 */
errno_t load_fits(const char *__restrict file_name,
                  const char *__restrict ID_name,
                  int      errmode,
                  imageID *IDout)
{
    IMGID imgout = imgid_make_from_name(ID_name);

    errno_t retval = load_fits_into_table(file_name, &imgout, errmode);

    if (IDout != NULL)
    {
        *IDout = imgout.ID;
    }

    return retval;
}

static MILK_HOT errno_t loadfits_compute(const MILK_RUNNABLE *self)
{
    DEBUG_TRACE_FSTART();

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    IMGID imgout = imgid_make_from_name(outimname);
    FUNC_CHECK_RETURN(load_fits_into_table(infilename, &imgout, FITSIOerrmode));
    if (fps_cli_is_standalone() && imgout.md != NULL && imgout.md[0].shared == 0)
    {
        /* this process's own memory goes when the command exits */
        fprintf(stderr, "loadfits: '%s' would be lost when this command exits: name it @S:%s\n",
                outimname, imgout.name);
        return RETURN_FAILURE;
    }

    MILK_PROCINFO_END(self)
    DEBUG_TRACE_FEXIT();
    return RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_COREMOD_iofits_loadfits = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name         = "loadfits",
              .cmdkey           = "loadfits",
              .description      = "load FITS format file",
              .description_long = "Load a FITS file from disk into a shared memory image stream. "
                                  "Supports 2D and 3D images with automatic data type "
                                  "detection." },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(loadfits),
    .compute = loadfits_compute,
};

EXPORT_FPSEXEC(milk, "iofits-loadfits", runnable_COREMOD_iofits_loadfits);
