// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    fps_lifecycle.c
 * @brief   Generic FPS lifecycle functions
 *
 * Implements init/conf/run/stop functions that handle
 * both local (_prefix) and shared-memory FPS modes.
 * Extracted from POC sections 2.6-2.9.
 */


#include "libmilkdata/milkdata.h"
#include "computeunit.h"
#include "fps_apply_process_settings.h"
#include "fps_checkparameter.h"
#include "fps_unit_startstop.h"


#include "fps_globals.h"


/**
 * @brief Auto-populate processinfo from trigger stream.
 *
 * Scans bindings for the first FPFLAG_TRIGGER_STREAM
 * parameter. If found and processinfo entries exist,
 * sets:
 *   .procinfo.triggersname  -> stream default value
 *   .procinfo.triggermode   -> SEMAPHORE (3)
 *   .procinfo.loopcntMax    -> -1 (infinite)
 *   .procinfo.enabled       -> ON
 *
 * @param fps       Connected FPS
 * @param bindings  Parameter bindings array
 * @param nb_b      Number of bindings
 */
void fps_autopopulate_trigger_stream(FPS *fps, FPS_CLI_BINDING *bindings, int nb_b)
{
    /* Find the first TRIGGER_STREAM binding */
    const char *trigger_name = NULL;
    for (int ii = 0; ii < nb_b; ii++)
    {
        if ((bindings[ii].fpflag & FPFLAG_TRIGGER_STREAM) &&
            (bindings[ii].type == FPTYPE_STREAMNAME))
        {
            trigger_name = (const char *) bindings[ii].ptr;
            break;
        }
    }

    if (trigger_name == NULL || trigger_name[0] == '\0')
    {
        return;
    }

    /* Only set if .procinfo.triggersname exists */
    int pidx = functionparameter_GetParamIndex(fps, ".procinfo.triggersname");
    if (pidx < 0)
    {
        return;
    }

    functionparameter_SetParamValue_STRING(fps, ".procinfo.triggersname", trigger_name);

    functionparameter_SetParamValue_INT64(fps, ".procinfo.triggermode",
                                          PROCESSINFO_TRIGGERMODE_SEMAPHORE);

    functionparameter_SetParamValue_INT64(fps, ".procinfo.loopcntMax", -1);

    functionparameter_SetParamValue_ONOFF(fps, ".procinfo.enabled", 1);
}


/**
 * @brief Initialize an FPS and register its parameter bindings.
 *
 * For local FPS names (prefixed with '_'), creates an in-process
 * FPS.  For shared-memory FPS names, creates an FPS in /dev/shm
 * with processinfo entries when requested.  In both cases, the
 * bindings array defines all parameters in the FPS.
 *
 * @param fps_name   FPS name (prefix '_' for local mode)
 * @param app_info   Application info (cmdkey, description)
 * @param bindings   Array of parameter bindings (C var <-> FPS)
 * @param nb_b       Number of bindings
 * @param procinfo   If nonzero, add processinfo entries
 * @return 0 on success, -1 on allocation failure
 */
int fps_generic_init(const char      *fps_name,
                     FPS_APP_INFO    *app_info,
                     FPS_CLI_BINDING *bindings,
                     int              nb_b,
                     int              procinfo)
{
    if (fps_name[0] == '_')
    {
        /* Local mode: in-process memory only */
        FPS *lfps = fps_local_get_or_create(fps_name, FUNCTION_PARAMETER_NBPARAM_DEFAULT);
        if (lfps == NULL)
        {
            return -1;
        }

        fps_init_from_bindings(lfps, app_info->cmdkey, app_info->description, bindings, nb_b);

        /* Count active params */
        {
            int  cnt   = 0;
            long nbmax = lfps->md->NBparamMAX;
            for (int pi = 0; pi < nbmax; pi++)
            {
                if (lfps->parray[pi].fpflag & FPFLAG_ACTIVE)
                {
                    cnt++;
                }
            }
            lfps->NBparamActive = cnt;
        }
        return 0;
    }

    /* Shared-memory mode: not while the unit runs (U9) */
    int lockfd = fps_unit_lock(fps_name, 1); // -1 while the FPS does not exist yet
    if (lockfd >= 0)
    {
        FPS fc  = { 0 };
        fc.SMfd = -1;
        if (fps_connect(fps_name, &fc, FPSCONNECT_SIMPLE) != -1)
        {
            for (int r = FPS_UNIT_RUN; r <= FPS_UNIT_CONF; r++)
            {
                FPS_UNIT_STATUS st;
                fps_unit_status_fps(&fc, (FPS_UNIT_ROLE) r, &st, FPS_UNIT_LOCKED);
                if (fps_unit_state_alive(st.state))
                {
                    fprintf(stderr, "%s %s: running, pid %d: stop it before fpsinit\n", fps_name,
                            fps_unit_role_name((FPS_UNIT_ROLE) r), (int) st.pid);
                    fps_disconnect(&fc);
                    fps_unit_unlock(lockfd);
                    return -1;
                }
            }
            fps_disconnect(&fc);
        }
    }

    FPS fps = function_parameter_FPCONFsetup(fps_name, FPSCMDCODE_FPSINIT);
    strncpy(fps.md->sourcefname, __FILE__, FPS_SRCDIR_STRLENMAX - 1);
    fps.md->sourceline      = __LINE__;
    fps.md->keywordarray[0] = '\0';
    strncpy(fps.md->description, app_info->description, FPS_DESCR_STRMAXLEN - 1);
    strncpy(fps.md->helptext, app_info->description, FPS_HELPTEXT_STRMAXLEN - 1);

    if (procinfo)
    {
        fps.cmdset.flags |= CLICMDFLAG_PROCINFO;
        fps_add_processinfo_entries(&fps);
    }

    fps_init_from_bindings(&fps, app_info->cmdkey, app_info->description, bindings, nb_b);

    /* Auto-populate processinfo from trigger stream */
    fps_autopopulate_trigger_stream(&fps, bindings, nb_b);

    fps_disconnect(&fps);

    /* Whoever starts the unit later, its worker gets this environment (U8) */
    if (fps_unit_env_capture(fps_name) != 0)
    {
        fprintf(stderr, "%s: cannot write the environment snapshot: %s\n", fps_name,
                strerror(errno));
    }
    fps_unit_unlock(lockfd);
    return 0;
}


/**
 * @brief Check if bindings have a trigger stream.
 *
 * @param bindings  Parameter bindings array
 * @param nb_b      Number of bindings
 * @return          1 if trigger stream found
 */
int fps_check_has_trigger_binding(FPS_CLI_BINDING *bindings, int nb_b)
{
    for (int ii = 0; ii < nb_b; ii++)
    {
        if ((bindings[ii].fpflag & FPFLAG_TRIGGER_STREAM) &&
            (bindings[ii].type == FPTYPE_STREAMNAME))
        {
            return 1;
        }
    }
    return 0;
}


/**
 * @brief Force semaphore-triggered loop mode for -loops flag.
 *
 * Finds the trigger stream from the bindings (local variable
 * first, then FPS shared memory, then .procinfo.triggersname
 * as fallback).  Configures loopcntMax=-1, enabled=ON, and
 * triggermode=SEMAPHORE.  Falls back to DELAY if no trigger
 * stream is found.
 *
 * @param fps       Connected FPS
 * @param bindings  Parameter bindings array
 * @param nb_b      Number of bindings
 */
void fps_loop_override_trigger(FPS *fps, FPS_CLI_BINDING *bindings, int nb_b)
{
    /*
     * Find trigger stream from bindings.
     * First try the local C variable (ptr).
     * If empty (CLI sync hasn't run yet), read from FPS shared memory instead.
     */
    const char *trigger_name                             = NULL;
    char        trigger_kw[FUNCTION_PARAMETER_STRMAXLEN] = "";
    char        current_ts[FUNCTION_PARAMETER_STRMAXLEN] = "";

    for (int ii = 0; ii < nb_b; ii++)
    {
        if ((bindings[ii].fpflag & FPFLAG_TRIGGER_STREAM) &&
            (bindings[ii].type == FPTYPE_STREAMNAME))
        {
            /* Try local variable first */
            const char *local = (const char *) bindings[ii].ptr;
            if (local != NULL && local[0] != '\0')
            {
                trigger_name = local;
            }
            else
            {
                // Local var empty -- CLI sync hasn't populated it yet. Read from FPS shared memory.
                strncpy(trigger_kw, bindings[ii].fpskeyword, sizeof(trigger_kw) - 1);
            }
            break;
        }
    }

    // Read trigger name from FPS if local var was empty but we found the binding keyword.
    if (trigger_name == NULL && trigger_kw[0] != '\0')
    {
        long pidx = functionparameter_GetParamIndex(fps, trigger_kw);
        if (pidx >= 0)
        {
            strncpy(current_ts, functionparameter_GetParamPtr_STRING(fps, trigger_kw),
                    sizeof(current_ts) - 1);
            if (current_ts[0] != '\0')
            {
                trigger_name = current_ts;
            }
        }
    }

    // If still no trigger stream, try .procinfo.triggersname as last resort.
    if (trigger_name == NULL || trigger_name[0] == '\0')
    {
        long pidx = functionparameter_GetParamIndex(fps, ".procinfo.triggersname");
        if (pidx >= 0)
        {
            strncpy(current_ts, functionparameter_GetParamPtr_STRING(fps, ".procinfo.triggersname"),
                    sizeof(current_ts) - 1);
            if (current_ts[0] != '\0')
            {
                trigger_name = current_ts;
            }
        }
    }

    printf("\033[33m-loops\033[0m Stream semaphore trigger\n");

    /* Force loop count and enable */
    functionparameter_SetParamValue_INT64(fps, ".procinfo.loopcntMax", -1);
    printf("  .procinfo.loopcntMax  = -1 (infinite)\n");

    functionparameter_SetParamValue_ONOFF(fps, ".procinfo.enabled", 1);
    printf("  .procinfo.enabled     = ON\n");

    if (trigger_name != NULL && trigger_name[0] != '\0')
    {
        functionparameter_SetParamValue_STRING(fps, ".procinfo.triggersname", trigger_name);
        printf("  .procinfo.triggersname = %s\n", trigger_name);

        functionparameter_SetParamValue_INT64(fps, ".procinfo.triggermode",
                                              PROCESSINFO_TRIGGERMODE_SEMAPHORE);
        printf("  .procinfo.triggermode = %d (SEMAPHORE)\n", PROCESSINFO_TRIGGERMODE_SEMAPHORE);
    }
    else
    {
        PRINT_WARNING("[-loops] No trigger stream found -- semaphore trigger not configured.");
        PRINT_WARNING("  Loop will use delay mode. To fix, flag a stream parameter with "
                      "FPFLAG_TRIGGER_STREAM.");

        functionparameter_SetParamValue_INT64(fps, ".procinfo.triggermode",
                                              PROCESSINFO_TRIGGERMODE_DELAY);
        printf("  .procinfo.triggermode = %d (DELAY)\n", PROCESSINFO_TRIGGERMODE_DELAY);
    }
}


/**
 * @brief Force delay-loop settings for -loopd mode.
 *
 * Sets triggermode=DELAY, loopcntMax=-1, enabled=ON,
 * and triggerdelay to the specified seconds value.
 *
 * @param fps       Connected FPS
 * @param delay_sec Delay between iterations (seconds)
 */
void fps_loop_override_delay(FPS *fps, double delay_sec)
{
    printf("\033[33m-loopd\033[0m Delay loop (%.6f sec)\n", delay_sec);

    functionparameter_SetParamValue_INT64(fps, ".procinfo.loopcntMax", -1);
    printf("  .procinfo.loopcntMax  = -1 (infinite)\n");

    functionparameter_SetParamValue_ONOFF(fps, ".procinfo.enabled", 1);
    printf("  .procinfo.enabled     = ON\n");

    functionparameter_SetParamValue_INT64(fps, ".procinfo.triggermode",
                                          PROCESSINFO_TRIGGERMODE_DELAY);
    printf("  .procinfo.triggermode = %d (DELAY)\n", PROCESSINFO_TRIGGERMODE_DELAY);

    struct timespec tspec = { .tv_sec = delay_sec };
    tspec.tv_nsec         = (long) ((delay_sec - tspec.tv_sec) * 1e9);
    functionparameter_SetParamValue_TIMESPEC(fps, ".procinfo.triggerdelay", tspec);
    printf("  .procinfo.triggerdelay = %.6f sec\n", delay_sec);
}


/**
 * @brief Start the FPS configuration monitoring loop.
 *
 * For local FPS names, prints a message and returns.
 * For shared-memory FPS names, enters FPS_CONF_STD_BODY
 * which monitors parameter changes.  Optionally calls
 * confcheck_fn at each iteration for custom validation.
 *
 * @param fps_name     FPS name
 * @param loop         If nonzero, run continuously
 * @param confcheck_fn Optional callback for custom checks
 * @return 0 on success, nonzero on error
 */
int fps_generic_conf_cb(const char *fps_name, int loop, errno_t (*confcheck_fn)(void))
{
    if (fps_name[0] == '_')
    {
        printf("Local FPS '%s' -- "
               "monitoring loop skipped.\n",
               fps_name);
        return 0;
    }

    // #define FPS_CONF_STD_BODY(fps_name, loop, BLOCK_VAR_MAP, BLOCK_VALIDATE)
    FPS fps;
    loop ? printf("Starting configuration process loop for '%s'\n", fps_name)
         : printf("Running single configuration step for '%s'\n", fps_name);

    /* the conf loop is the unit's conf role; a single step is not */
    if (loop && fps_unit_role_begin(fps_name, FPS_UNIT_CONF) != 0)
    {
        return 1;
    }
    fps =
        function_parameter_FPCONFsetup(fps_name, loop ? FPSCMDCODE_CONFSTART : FPSCMDCODE_FPSINIT);
    // BLOCK_VAR_MAP // {}
    fps_unit_notify_connected();

    // FPS_LOCALSTATUS_CONFLOOP is == to loop, by means of function_parameter_FPCONFsetup
    // let's do one iter in all cases
    int first_iter = 1;
    do
    {
        int updated = function_parameter_FPCONFloopstep(&fps);
        fps_unit_tick(-1);
        if (updated || first_iter)
        {
            if (confcheck_fn != NULL)
            {
                dcfpsptr = &fps;
                confcheck_fn();
            }
            functionparameter_CheckParametersAll(&fps);
        }
        if (first_iter)
        {
            fps_unit_notify_ready(); /* initial validation and parameter check completed */
            first_iter = 0;
        }
        if (!updated)
        {
            continue;
        }
        struct timespec slp = { 0, 10000000L };
        nanosleep(&slp, NULL);

    } while (loop && (fps.localstatus & FPS_LOCALSTATUS_CONFLOOP));

    function_parameter_FPCONFexit(&fps);
    if (loop)
    {
        fps_unit_role_end(0);
    }
    return RETURN_SUCCESS;
}


/**
 * @brief Start the FPS configuration loop without a custom
 *        check callback (convenience wrapper).
 *
 * @param fps_name  FPS name
 * @param loop      If nonzero, run continuously
 * @return 0 on success
 */
int fps_generic_conf(const char *fps_name, int loop)
{
    return fps_generic_conf_cb(fps_name, loop, NULL);
}


/** @brief Print the parameter errors CheckParametersAll() left in @fps. */
static void print_parameter_validation_errors(const FPS *fps)
{
    for (long ii = 0; ii < fps->md->msgcnt; ii++)
    {
        if (fps->md->msgcode[ii] & FPS_MSG_FLAG_ERROR)
        {
            long pindex = fps->md->msgpindex[ii];
            if (pindex >= 0 && pindex < fps->md->NBparamMAX)
            {
                fprintf(stderr, "  \033[31mParameter '%s' error: %s\033[0m\n",
                        fps->parray[pindex].keywordfull, fps->md->message[ii]);
            }
            else
            {
                fprintf(stderr, "  \033[31mError: %s\033[0m\n", fps->md->message[ii]);
            }
        }
    }
}


/**
 * @brief Execute the FPS compute function.
 *
 * Connects to the FPS, applies argv via
 * fps_process_argv_and_sync(), checks the parameters
 * (confcheck_fn, then CheckParametersAll), then invokes
 * the compute function.  For local FPS names, creates
 * the FPS in-process if it doesn't exist yet.
 * For shared-memory FPS, performs a two-phase
 * connect (SIMPLE for CLI sync, then RUN for
 * stream loading), and runs as the unit's run role.
 *
 * @param fps_name      FPS name
 * @param app_info      Application identity
 * @param bindings      Parameter bindings
 * @param nb_b          Number of bindings
 * @param compute_fn    Compute function of the runnable
 *                      (MILK_PROCINFO_* loop)
 * @param confcheck_fn  Optional custom parameter check
 * @return 0 on success, 1 on failure
 */
int fps_generic_run(const char      *fps_name,
                    FPS_APP_INFO    *app_info,
                    FPS_CLI_BINDING *bindings,
                    int              nb_b,
                    fps_compute_fn   compute_fn,
                    fps_confcheck_fn confcheck_fn)
{
    FPS fps = { 0 };

    if (fps_name[0] == '_')
    {
        FPS *lfps = fps_local_get_or_create(fps_name, FUNCTION_PARAMETER_NBPARAM_DEFAULT);
        if (lfps == NULL)
        {
            return -1;
        }
        if (lfps->NBparam == 0)
        {
            fps_generic_init(fps_name, app_info, bindings, nb_b, 0);
        }
        fps = *lfps;
        fps_process_argv_and_sync(&fps, bindings, nb_b);

        /* Validate parameters and check the CHECKOK flag */
        functionparameter_CheckParametersAll(&fps);
        if (!(fps.md->status & FUNCTION_PARAMETER_STRUCT_STATUS_CHECKOK))
        {
            PRINT_ERROR("FPS '%s' parameter validation failed (%lu errors). Cannot run.", fps_name,
                        (unsigned long) fps.md->conferrcnt);
            print_parameter_validation_errors(&fps);
            return 1;
        }
    }
    else
    {
        if (fps_unit_role_begin(fps_name, FPS_UNIT_RUN) != 0)
        {
            return 1;
        }
        /* Phase 1: connect SIMPLE to apply CLI
         * args before streams are loaded. */
        fps.SMfd = -1;
        if (fps_connect(fps_name, &fps, FPSCONNECT_SIMPLE) == -1)
        {
            PRINT_ERROR("FPS '%s' not found. Run 'fpsinit' first.", fps_name);
            fps_unit_notify_failed(ENOENT, "FPS not found");
            fps_unit_role_end(1);
            return 1;
        }
        fps_process_argv_and_sync(&fps, bindings, nb_b);

        /* Validate parameters once, in the process that runs (U5) */
        if (confcheck_fn != NULL)
        {
            dcfpsptr = &fps;
            confcheck_fn();
            dcfpsptr = NULL;
        }
        functionparameter_CheckParametersAll(&fps);
        if (!(fps.md->status & FUNCTION_PARAMETER_STRUCT_STATUS_CHECKOK))
        {
            PRINT_ERROR("FPS '%s' parameter validation failed (%lu errors). Cannot run.", fps_name,
                        (unsigned long) fps.md->conferrcnt);
            print_parameter_validation_errors(&fps);
            fps_unit_notify_failed(EINVAL, "parameter check failed (%lu errors)",
                                   (unsigned long) fps.md->conferrcnt);
            fps_disconnect(&fps);
            fps_unit_role_end(1);
            return 1;
        }

        fps_disconnect(&fps);
        fps_unit_notify_connected();

        /* Phase 2: reconnect as RUN -- streams
         * now load with CLI-updated values. */
        if (fps_connect(fps_name, &fps, FPSCONNECT_RUN) == -1)
        {
            PRINT_ERROR("Error: FPS '%s' not found. Run 'fpsinit' first.", fps_name);
            fps_unit_notify_failed(ENOENT, "FPS not found");
            fps_unit_role_end(1);
            return 1;
        }
    }

    fflush(stdout);

    /* Apply process-level settings (taskset,
     * cset, OMP_NUM_THREADS) from FPS params.
     * Must happen before compute_fn() so that
     * OpenMP picks up thread count and CPU
     * affinity is in effect for the loop. */
    fps_apply_process_settings(&fps);

    /*
     * The compute function (MILK_PROCINFO_INIT/
     * LOOPSTART/END)
     * manages its own processinfo loop and
     * loopcntMax termination internally.
     *
     * Setting dcfpsptr here allows the macro
     * to pick up all FPS-derived settings
     * (triggermode, loopcntMax, MeasureTiming...)
     * at its own processinfo_setup time.
     */
    /*
     * Set FPS_name (the global that dcfpsname
     * copies from) so processinfo_setup inside
     * compute_fn() gets a valid process name.
     */
    strncpy(FPS_name, fps_name, STRINGMAXLEN_FPS_NAME - 1);
    FPS_name[STRINGMAXLEN_FPS_NAME - 1] = '\0';

    dcfpsptr       = &fps;
    dcfpsbindings  = bindings;
    dcfpsnbindings = nb_b;

    /* fpsexec only (the milk CLI keeps its own handlers): SIGINT/SIGTERM/SIGHUP make
     * processinfo_loopstep() end the loop, then MILK_PROCINFO_END cleans up processinfo.
     * A stuck process is SIGKILLed 200 ms after the first signal; a second signal kills at once. */
    processinfo_CatchSignals();

    int rc = (compute_fn() == RETURN_SUCCESS) ? 0 : 1;

    processinfo_RestoreSignals();

    dcfpsptr       = NULL;
    dcfpsbindings  = NULL;
    dcfpsnbindings = 0;
    printf("ran as PID %ld\n", (long) getpid());
    if (fps_name[0] != '_')
    {
        /* the run is over: no commanded run, no loop, no run process left in the FPS */
        fps.md->status &=
            ~(FUNCTION_PARAMETER_STRUCT_STATUS_CMDRUN | FUNCTION_PARAMETER_STRUCT_STATUS_RUNLOOP);
        if (fps.md->runpid == getpid())
        {
            fps.md->runpid = 0;
        }
        fps_disconnect(&fps);
        fps_unit_role_end(rc);
    }

    return rc;
}


/**
 * @brief Generically stops a running FPS process by name.
 */
int fps_generic_runstop(const char *fps_name)
{
    if (fps_name[0] == '_')
    {
        printf("Local FPS '%s' -- stop signal "
               "ignored (lifetime limited to "
               "process).\n",
               fps_name);
        return 0;
    }
    return fps_unit_stop(fps_name, FPS_UNIT_RUN, 0);
}


/**
 * @brief Generically stops the configuration phase of an FPS process.
 */
int fps_generic_confstop(const char *fps_name)
{
    if (fps_name[0] == '_')
    {
        printf("Local FPS '%s' -- stop signal "
               "ignored (lifetime limited to "
               "process).\n",
               fps_name);
        return 0;
    }
    return fps_unit_stop(fps_name, FPS_UNIT_CONF, 0);
}
