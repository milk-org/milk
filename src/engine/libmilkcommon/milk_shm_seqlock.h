// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    milk_shm_seqlock.h
 * @brief   Header-only lock-free ping-pong 2-slice SHM helper for ImageStreamIO streams
 *
 * Provides zero-allocation, wait-free atomic buffer swapping over standard 3D
 * ImageStreamIO streams of shape `[Nx, Ny, 2]` (or 2D `[Nx, 2]`).
 *
 * Protocol:
 *   - Writer calls `milk_shm_pingpong_begin_write(im)` to obtain the inactive
 *     slice index `w = (cnt1 + 1) & 1`, writes its payload into slice `w`, and
 *     publishes atomically with `milk_shm_pingpong_commit_write(im, w)` (which
 *     issues an `__ATOMIC_RELEASE` fence before updating `cnt1`, then increments
 *     `cnt0` with `__ATOMIC_RELEASE` and posts semaphores).
 *   - Reader polls `milk_shm_pingpong_try_acquire(im, &last_cnt0, &slice)` using
 *     `__ATOMIC_ACQUIRE` loads. If a new commit arrived, it copies or reads from
 *     `slice` and calls `milk_shm_pingpong_verify_read(im, expected_cnt0)` after
 *     reading to guarantee the writer did not lap the 2-slot buffer mid-read.
 */

#ifndef MILK_SHM_SEQLOCK_H
#define MILK_SHM_SEQLOCK_H

#include <stdint.h>
#include <stddef.h>
#include <time.h>

#include "ImageStreamIO/ImageStreamIO.h"

#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief Begin writing a new payload into the inactive ping-pong slice.
 *
 * @param im  Pointer to an ImageStreamIO IMAGE with 2 slices (last axis size == 2).
 * @return    Inactive slice index `0` or `1` safe to overwrite.
 */
static inline uint32_t milk_shm_pingpong_begin_write(IMAGE *im)
{
    uint64_t cur_slice = __atomic_load_n(&im->md[0].cnt1, __ATOMIC_ACQUIRE);
    uint32_t w         = (uint32_t) ((cur_slice + 1ULL) & 1ULL);
    __atomic_store_n(&im->md[0].write, (uint8_t) 1u, __ATOMIC_RELEASE);
    return w;
}

/**
 * @brief Atomically commit a completed ping-pong slice and notify waiters.
 *
 * @param im           Pointer to the ImageStreamIO IMAGE.
 * @param write_slice  Slice index (`0` or `1`) previously returned by begin_write.
 */
static inline void milk_shm_pingpong_commit_write(IMAGE *im, uint32_t write_slice)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    im->md[0].writetime = ts;
    im->md[0].atime     = ts;

    /* Ensure all payload stores to `write_slice` become globally visible before
     * publishing the new active slice index (`cnt1`) and incrementing `cnt0`. */
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&im->md[0].cnt1, (uint64_t) (write_slice & 1u), __ATOMIC_RELEASE);
    uint64_t next_cnt0 = __atomic_load_n(&im->md[0].cnt0, __ATOMIC_RELAXED) + 1ULL;
    __atomic_store_n(&im->md[0].cnt0, next_cnt0, __ATOMIC_RELEASE);
    __atomic_store_n(&im->md[0].write, (uint8_t) 0u, __ATOMIC_RELEASE);

    if (im->semptr != NULL && im->md[0].sem > 0)
    {
        ImageStreamIO_sempost(im, -1);
    }
}

/**
 * @brief Non-blocking check for a new committed ping-pong slice.
 *
 * Intended for real-time consumer hot paths (zero mutexes, zero syscalls).
 *
 * @param im              Pointer to the ImageStreamIO IMAGE.
 * @param last_cnt0       In/out: consumer's last observed `cnt0`. Updated on success.
 * @param read_slice_out  Out: active slice index (`0` or `1`) containing the payload.
 * @return                `1` if a new slice is ready, `0` if unchanged or not yet published.
 */
static inline int milk_shm_pingpong_try_acquire(const IMAGE *im,
                                                uint64_t    *last_cnt0,
                                                uint32_t    *read_slice_out)
{
    if (im == NULL || im->md == NULL || last_cnt0 == NULL || read_slice_out == NULL)
    {
        return 0;
    }

    uint64_t c0 = __atomic_load_n(&im->md[0].cnt0, __ATOMIC_ACQUIRE);
    if (c0 == 0ULL || c0 == *last_cnt0)
    {
        return 0;
    }

    uint64_t s1 = __atomic_load_n(&im->md[0].cnt1, __ATOMIC_ACQUIRE);
    /* Re-check cnt0 to ensure (cnt0, cnt1) form a consistent published pair. */
    uint64_t c0_post = __atomic_load_n(&im->md[0].cnt0, __ATOMIC_ACQUIRE);
    if (c0_post != c0)
    {
        /* A concurrent commit just landed; defer cleanly to the next poll or retry. */
        return 0;
    }

    *last_cnt0      = c0;
    *read_slice_out = (uint32_t) (s1 & 1ULL);
    return 1;
}

/**
 * @brief Verify that the writer did not lap the 2-slot buffer while the reader copied it.
 *
 * A 2-slice ping-pong buffer stays intact during a read as long as `cnt0` has advanced
 * by at most 1 (the writer may start writing the *other* slice, incrementing `cnt0` once
 * upon completion, without touching `read_slice`). If `cnt0 - acquired_cnt0 >= 2` (or
 * `cnt0 == acquired_cnt0 + 1` while `write != 0`), the writer may have begun overwriting
 * `read_slice` and the reader should retry.
 *
 * @param im             Pointer to the ImageStreamIO IMAGE.
 * @param acquired_cnt0  The `cnt0` value returned via `*last_cnt0` by try_acquire.
 * @return               `1` if the read is guaranteed torn-free, `0` if lapped (retry).
 */
static inline int milk_shm_pingpong_verify_read(const IMAGE *im, uint64_t acquired_cnt0)
{
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t c0_now = __atomic_load_n(&im->md[0].cnt0, __ATOMIC_ACQUIRE);
    if (c0_now == acquired_cnt0)
    {
        return 1;
    }
    if (c0_now == acquired_cnt0 + 1ULL)
    {
        uint8_t wr = __atomic_load_n(&im->md[0].write, __ATOMIC_ACQUIRE);
        return (wr == 0u) ? 1 : 0;
    }
    return 0;
}

/**
 * @brief Byte offset of slice `s` (`0` or `1`) in a 2-slice float32 ping-pong stream.
 *
 * @param elems_per_slice  Number of elements in one slice (e.g. `Nx * Ny`).
 * @param slice            Slice index (`0` or `1`).
 * @return                 Element offset into `im->array.F`.
 */
static inline size_t milk_shm_pingpong_slice_offset(size_t elems_per_slice, uint32_t slice)
{
    return (size_t) (slice & 1u) * elems_per_slice;
}

#ifdef __cplusplus
}
#endif

#endif /* MILK_SHM_SEQLOCK_H */
