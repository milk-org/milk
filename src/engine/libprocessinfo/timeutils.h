// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file timeutils.h
 * @brief #include <errno.h> // errno_t
 */

/**
 * @file timeutils.h
 */

#ifndef _CLICORE_TIMEUTILS_H
#define _CLICORE_TIMEUTILS_H

#include <stdint.h>
#include <time.h>

//#include <errno.h> // errno_t

// holds "%04d-%02d-%02dT%02d:%02d:%02d.%09ldZ" + \0 + 1 char extra
#define TIMESTRINGLEN 32

// handles leap seconds better than CLOCK_REALTIME
// Really we should go get CLOCK_ISIO here
#include "ImageStreamIO/ImageStreamIO.h"
#ifndef CLOCK_MILK
#    define CLOCK_MILK CLOCK_ISIO
#endif

#define TZ_MILK_STR "HST"        // Name of timezone to use in FITS headers.
#define TZ_MILK_UTC_OFF -36000.0 // Offset east of UTC in seconds for TZ_MILK_STR

#ifndef __STDC_LIB_EXT1__
typedef int errno_t;
#endif

errno_t milk_clock_gettime(struct timespec *tnow_p);

errno_t mkUTtimestring_nanosec(char *timestring, struct timespec tnow);
errno_t mkUTtimestring_nanosec_now(char *timestring);

errno_t mkUTtimestring_microsec(char *timestring, struct timespec tnow);
errno_t mkUTtimestring_microsec_now(char *timestring);

errno_t mkUTtimestring_millisec(char *timestring, struct timespec tnow);
errno_t mkUTtimestring_millisec_now(char *timestring);

errno_t mkUTtimestring_sec(char *timestring, struct timespec tnow);
errno_t mkUTtimestring_sec_now(char *timestring);

int64_t timespec_to_ns(struct timespec ts);

struct timespec ns_to_timespec(int64_t ns);

int64_t timespec_diff_ns(struct timespec start, struct timespec end);

struct timespec timespec_diff(struct timespec start, struct timespec end);

double timespec_diff_double(struct timespec start, struct timespec end);

void timedouble_to_UTC_timeofdaystring(double timedouble, char *buf, size_t buflen);

#endif
