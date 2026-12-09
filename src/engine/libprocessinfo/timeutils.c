// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file timeutils.c
 */


#include "timeutils.h"

#include "milkDebugTools.h"

#ifndef RETURN_SUCCESS
#    define RETURN_SUCCESS 0
#endif


/**
 * @brief Gets the current time using the standard milk clock.
 */
errno_t milk_clock_gettime(struct timespec *tnow_p)
{
    return clock_gettime(CLOCK_MILK, tnow_p);
}


/**
 * @brief Format a timespec as an ISO 8601 UTC string with
 *        nanosecond precision.
 *
 * Output format: "YYYY-MM-DDThh:mm:ss.nnnnnnnnnZ"
 *
 * @param timestring  Buffer of at least TIMESTRINGLEN bytes
 * @param tnow        Timestamp to format
 * @return RETURN_SUCCESS
 */
errno_t mkUTtimestring_nanosec(char *timestring, struct timespec tnow)
{
    struct tm *uttime;
    time_t     tvsec0;

    tvsec0 = tnow.tv_sec;
    uttime = gmtime(&tvsec0);


    {
        int slen = snprintf(timestring, TIMESTRINGLEN, "%04d-%02d-%02dT%02d:%02d:%02d.%09ldZ",
                            1900 + uttime->tm_year, 1 + uttime->tm_mon, uttime->tm_mday,
                            uttime->tm_hour, uttime->tm_min, uttime->tm_sec, tnow.tv_nsec);
        if (slen < 1)
        {
            PRINT_ERROR("snprintf wrote <1 char");
            abort(); // can't handle this error any other way
        }
        if (slen >= TIMESTRINGLEN)
        {
            PRINT_ERROR("snprintf string truncation");
            abort(); // can't handle this error any other way
        }
    }

    return RETURN_SUCCESS;
}


/**
 * @brief Formats the current time as a UT string with nanosecond precision.
 */
errno_t mkUTtimestring_nanosec_now(char *timestring)
{
    struct timespec tnow;

    clock_gettime(CLOCK_MILK, &tnow);
    mkUTtimestring_nanosec(timestring, tnow);

    return RETURN_SUCCESS;
}


/**
 * @brief Format a timespec as an ISO 8601 UTC string with
 *        microsecond precision.
 *
 * Output format: "YYYY-MM-DDThh:mm:ss.uuuuuuZ"
 *
 * @param timestring  Buffer of at least TIMESTRINGLEN bytes
 * @param tnow        Timestamp to format
 * @return RETURN_SUCCESS
 */
errno_t mkUTtimestring_microsec(char *timestring, struct timespec tnow)
{
    struct tm *uttime;
    time_t     tvsec0;

    tvsec0 = tnow.tv_sec;
    uttime = gmtime(&tvsec0);

    {
        int slen =
            snprintf(timestring, TIMESTRINGLEN, "%04d-%02d-%02dT%02d:%02d:%02d.%06ldZ",
                     1900 + uttime->tm_year, 1 + uttime->tm_mon, uttime->tm_mday, uttime->tm_hour,
                     uttime->tm_min, uttime->tm_sec, (long) (tnow.tv_nsec / 1000));
        if (slen < 1)
        {
            PRINT_ERROR("snprintf wrote <1 char");
            abort(); // can't handle this error any other way
        }
        if (slen >= TIMESTRINGLEN)
        {
            PRINT_ERROR("snprintf string truncation");
            abort(); // can't handle this error any other way
        }
    }


    return RETURN_SUCCESS;
}


/**
 * @brief Formats the current time as a UT string with microsecond precision.
 */
errno_t mkUTtimestring_microsec_now(char *timestring)
{
    struct timespec tnow;

    clock_gettime(CLOCK_MILK, &tnow);
    mkUTtimestring_microsec(timestring, tnow);

    return RETURN_SUCCESS;
}


/**
 * @brief Format a timespec as an ISO 8601 UTC string with
 *        millisecond precision.
 *
 * Output format: "YYYY-MM-DDThh:mm:ss.mmmZ"
 *
 * @param timestring  Buffer of at least TIMESTRINGLEN bytes
 * @param tnow        Timestamp to format
 * @return RETURN_SUCCESS
 */
errno_t mkUTtimestring_millisec(char *timestring, struct timespec tnow)
{
    struct tm *uttime;
    time_t     tvsec0;

    tvsec0 = tnow.tv_sec;
    uttime = gmtime(&tvsec0);


    {
        int slen =
            snprintf(timestring, TIMESTRINGLEN, "%04d-%02d-%02dT%02d:%02d:%02d.%03ldZ",
                     1900 + uttime->tm_year, 1 + uttime->tm_mon, uttime->tm_mday, uttime->tm_hour,
                     uttime->tm_min, uttime->tm_sec, (long) (tnow.tv_nsec / 1000000));
        if (slen < 1)
        {
            PRINT_ERROR("snprintf wrote <1 char");
            abort(); // can't handle this error any other way
        }
        if (slen >= TIMESTRINGLEN)
        {
            PRINT_ERROR("snprintf string truncation");
            abort(); // can't handle this error any other way
        }
    }

    return RETURN_SUCCESS;
}

/**
 * @brief Formats the current time as a UT string with millisecond precision.
 */
errno_t mkUTtimestring_millisec_now(char *timestring)
{
    struct timespec tnow;

    clock_gettime(CLOCK_MILK, &tnow);
    mkUTtimestring_millisec(timestring, tnow);

    return RETURN_SUCCESS;
}


/**
 * @brief Format a timespec as an ISO 8601 UTC string with
 *        second precision.
 *
 * Output format: "YYYY-MM-DDThh:mm:ssZ"
 *
 * @param timestring  Buffer of at least TIMESTRINGLEN bytes
 * @param tnow        Timestamp to format
 * @return RETURN_SUCCESS
 */
errno_t mkUTtimestring_sec(char *timestring, struct timespec tnow)
{
    struct tm *uttime;
    time_t     tvsec0;

    tvsec0 = tnow.tv_sec;
    uttime = gmtime(&tvsec0);


    {
        int slen = snprintf(timestring, TIMESTRINGLEN, "%04d-%02d-%02dT%02d:%02d:%02dZ",
                            1900 + uttime->tm_year, 1 + uttime->tm_mon, uttime->tm_mday,
                            uttime->tm_hour, uttime->tm_min, uttime->tm_sec);
        if (slen < 1)
        {
            PRINT_ERROR("snprintf wrote <1 char");
            abort(); // can't handle this error any other way
        }
        if (slen >= TIMESTRINGLEN)
        {
            PRINT_ERROR("snprintf string truncation");
            abort(); // can't handle this error any other way
        }
    }

    return RETURN_SUCCESS;
}


/**
 * @brief Formats the current time as a UT string with second precision.
 */
errno_t mkUTtimestring_sec_now(char *timestring)
{
    struct timespec tnow;

    clock_gettime(CLOCK_MILK, &tnow);
    mkUTtimestring_sec(timestring, tnow);

    return RETURN_SUCCESS;
}


/**
 * @brief Convert a timespec to nanoseconds.
 */
int64_t timespec_to_ns(struct timespec ts)
{
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}


/**
 * @brief Convert nanoseconds to a normalised timespec.
 *
 * tv_nsec is in [0, 1e9), also for negative input (floor division).
 */
struct timespec ns_to_timespec(int64_t ns)
{
    struct timespec ts;
    int64_t         sec = ns / 1000000000LL;
    int64_t         rem = ns % 1000000000LL;

    if (rem < 0)
    {
        rem += 1000000000LL;
        sec -= 1;
    }
    ts.tv_sec  = sec;
    ts.tv_nsec = rem;
    return ts;
}


/**
 * @brief Compute end - start in nanoseconds.
 *
 * @param start  Earlier timestamp
 * @param end    Later timestamp
 */
int64_t timespec_diff_ns(struct timespec start, struct timespec end)
{
    return timespec_to_ns(end) - timespec_to_ns(start);
}


/**
 * @brief Compute the difference between two timespecs.
 *
 * @param start  Earlier timestamp
 * @param end    Later timestamp
 * @return end - start, normalised
 */
struct timespec timespec_diff(struct timespec start, struct timespec end)
{
    return ns_to_timespec(timespec_diff_ns(start, end));
}


/**
 * @brief Compute the difference between two timespecs
 *        as a double (seconds).
 *
 * @param start  Earlier timestamp
 * @param end    Later timestamp
 * @return Difference in seconds
 */
double timespec_diff_double(struct timespec start, struct timespec end)
{
    return 1e-9 * (double) timespec_diff_ns(start, end);
}


void timedouble_to_UTC_timeofdaystring(double timedouble, char *buf, size_t buflen)
{
    time_t     timet  = (time_t) timedouble;
    struct tm *timetm = gmtime(&timet);

    if (timetm == NULL)
    {
        snprintf(buf, buflen, "00:00:00.00");
        return;
    }

    float sec = 1.0f * timetm->tm_sec + (float) (timedouble - (double) ((long) timedouble));

    printf("TIME double     : %lf\n", timedouble);

    struct timespec tsnow;
    clock_gettime(CLOCK_MILK, &tsnow);
    double tdoublenow = 1.0 * tsnow.tv_sec + 1.0e-9 * tsnow.tv_nsec;
    printf("TIME double NOW : %lf\n", tdoublenow);

    printf("DATE from timedouble_to_UTC_timeofdaystring: %04d-%02d-%02d  %02d:%02d:%02d  %05.2f\n",
           1900 + timetm->tm_year, 1 + timetm->tm_mon, 1 + timetm->tm_mday, timetm->tm_hour,
           timetm->tm_min, timetm->tm_sec, (double) sec);

    snprintf(buf, buflen, "%02d:%02d:%05.2f", timetm->tm_hour, timetm->tm_min, (double) sec);
}
