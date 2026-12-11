// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file processinfo_futex.h
 * @brief Shared (inter-process) futex wake/wait helpers for processinfo telemetry (Linux only)
 */

#ifndef PROCESSINFO_FUTEX_H
#define PROCESSINFO_FUTEX_H

#ifdef __linux__

#    include <limits.h>
#    include <linux/futex.h>
#    include <stdint.h>
#    include <sys/syscall.h>
#    include <time.h>
#    include <unistd.h>

/**
 * @brief Wake all waiters on a shared (non-private) futex.
 *
 * @return syscall result (number of woken waiters, or -1).
 */
static inline long processinfo_futex_wake(uint32_t *addr)
{
    return syscall(SYS_futex, addr, FUTEX_WAKE, INT_MAX, NULL, NULL, 0);
}

/**
 * @brief Wait while *addr == expected, on a shared (non-private) futex.
 *
 * @param timeout  Relative timeout, NULL = wait forever.
 * @return 0 when woken, -1 with errno set (EAGAIN, ETIMEDOUT, EINTR).
 */
static inline long processinfo_futex_wait(uint32_t              *addr,
                                          uint32_t               expected,
                                          const struct timespec *timeout)
{
    return syscall(SYS_futex, addr, FUTEX_WAIT, expected, timeout, NULL, 0);
}

#endif // __linux__

#endif // PROCESSINFO_FUTEX_H
