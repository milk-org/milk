// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_futex.h
 * @brief Shared (inter-process) futex wake/wait helpers for the processinfo telemetry scanner
 */

#ifndef PINFOSCAN_FUTEX_H
#define PINFOSCAN_FUTEX_H

#include <errno.h>
#include <stdint.h>
#include <time.h>

#ifdef __linux__
#    include <limits.h>
#    include <linux/futex.h>
#    include <sys/syscall.h>
#    include <unistd.h>
#endif

/**
 * @brief Wake all waiters on a shared (non-private) futex.
 *
 * @return syscall result (number of woken waiters, or -1), 0 on non-Linux.
 */
static inline long pinfoscan_futex_wake(uint32_t *addr)
{
#ifdef __linux__
    return syscall(SYS_futex, addr, FUTEX_WAKE, INT_MAX, NULL, NULL, 0);
#else
    (void) addr;
    return 0;
#endif
}

/**
 * @brief Wait while *addr == expected, on a shared (non-private) futex.
 *
 * @param timeout  Relative timeout, NULL = wait forever.
 * @return 0 when woken, -1 with errno set (EAGAIN, ETIMEDOUT, EINTR); non-Linux: -1, ENOSYS.
 */
static inline long pinfoscan_futex_wait(uint32_t              *addr,
                                        uint32_t               expected,
                                        const struct timespec *timeout)
{
#ifdef __linux__
    return syscall(SYS_futex, addr, FUTEX_WAIT, expected, timeout, NULL, 0);
#else
    (void) addr;
    (void) expected;
    (void) timeout;
    errno = ENOSYS;
    return -1;
#endif
}

#endif // PINFOSCAN_FUTEX_H
