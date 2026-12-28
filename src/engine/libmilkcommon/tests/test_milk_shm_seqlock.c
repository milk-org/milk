// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_milk_shm_seqlock.c
 * @brief   Concurrent stress test for header-only lock-free ping-pong SHM seqlock
 *
 * Verifies 0 torn reads over >= 200,000 writer commits across a real multi-threaded
 * writer/reader pair operating on a 2-slice `[N, 2]` ImageStreamIO IMAGE buffer.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "milk_shm_seqlock.h"

#define TEST_SLICE_ELEMS 256u
#define TEST_NUM_WRITES  250000u

typedef struct
{
    IMAGE        im;
    IMAGE_METADATA md;
    float        buf[2u * TEST_SLICE_ELEMS];
    atomic_int   done;
    uint64_t     reads_ok;
    uint64_t     reads_lapped;
    uint64_t     torn_reads;
} test_ctx_t;

static void *writer_thread(void *arg)
{
    test_ctx_t *ctx = (test_ctx_t *) arg;
    for (uint32_t seq = 1u; seq <= TEST_NUM_WRITES; seq++)
    {
        uint32_t w   = milk_shm_pingpong_begin_write(&ctx->im);
        float   *dst = &ctx->im.array.F[milk_shm_pingpong_slice_offset(TEST_SLICE_ELEMS, w)];
        float    val = (float) seq;
        for (uint32_t i = 0; i < TEST_SLICE_ELEMS; i++)
        {
            /* Store a coherent signature across the entire slice (first == last == seq + i) */
            dst[i] = val + (float) (i & 15u);
        }
        milk_shm_pingpong_commit_write(&ctx->im, w);
    }
    atomic_store_explicit(&ctx->done, 1, memory_order_release);
    return NULL;
}

static void *reader_thread(void *arg)
{
    test_ctx_t *ctx       = (test_ctx_t *) arg;
    uint64_t    last_cnt0 = 0ULL;
    float       local[TEST_SLICE_ELEMS];

    for (;;)
    {
        uint32_t rslice   = 0u;
        uint64_t prev_c0  = last_cnt0;
        if (milk_shm_pingpong_try_acquire(&ctx->im, &last_cnt0, &rslice))
        {
            const float *src =
                &ctx->im.array.F[milk_shm_pingpong_slice_offset(TEST_SLICE_ELEMS, rslice)];
            memcpy(local, src, sizeof(local));

            if (!milk_shm_pingpong_verify_read(&ctx->im, last_cnt0))
            {
                /* Writer lapped us while copying; rewind last_cnt0 so we re-acquire cleanly. */
                ctx->reads_lapped++;
                last_cnt0 = prev_c0;
                continue;
            }

            /* Verify strict intra-slice consistency: local[i] == local[0] + (i & 15). */
            float base = local[0];
            int   bad  = (base <= 0.0f);
            for (uint32_t i = 1u; i < TEST_SLICE_ELEMS && !bad; i++)
            {
                if (local[i] != base + (float) (i & 15u))
                {
                    bad = 1;
                }
            }
            if (bad)
            {
                ctx->torn_reads++;
            }
            else
            {
                ctx->reads_ok++;
            }
        }
        else if (atomic_load_explicit(&ctx->done, memory_order_acquire) &&
                 __atomic_load_n(&ctx->im.md[0].cnt0, __ATOMIC_ACQUIRE) == last_cnt0)
        {
            break;
        }
    }
    return NULL;
}

int main(void)
{
    test_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));

    ctx.im.md         = &ctx.md;
    ctx.im.array.F    = ctx.buf;
    ctx.im.semptr     = NULL;
    ctx.md.naxis      = 2;
    ctx.md.size[0]    = TEST_SLICE_ELEMS;
    ctx.md.size[1]    = 2;
    ctx.md.nelement   = 2ULL * TEST_SLICE_ELEMS;
    ctx.md.datatype   = _DATATYPE_FLOAT;
    ctx.md.sem        = 0;
    ctx.md.cnt0       = 0;
    ctx.md.cnt1       = 1; /* so first write selects slice 0 */
    atomic_init(&ctx.done, 0);

    pthread_t tw, tr;
    if (pthread_create(&tr, NULL, reader_thread, &ctx) != 0 ||
        pthread_create(&tw, NULL, writer_thread, &ctx) != 0)
    {
        fprintf(stderr, "FAIL: pthread_create failed\n");
        return 1;
    }

    pthread_join(tw, NULL);
    pthread_join(tr, NULL);

    printf("milk_shm_seqlock: writes=%u reads_ok=%lu reads_lapped=%lu torn=%lu final_cnt0=%lu\n",
           TEST_NUM_WRITES, (unsigned long) ctx.reads_ok, (unsigned long) ctx.reads_lapped,
           (unsigned long) ctx.torn_reads, (unsigned long) ctx.md.cnt0);

    if (ctx.torn_reads != 0ULL)
    {
        fprintf(stderr, "FAIL: detected %lu torn reads!\n", (unsigned long) ctx.torn_reads);
        return 1;
    }
    if (ctx.reads_ok == 0ULL)
    {
        fprintf(stderr, "FAIL: reader observed 0 valid commits!\n");
        return 1;
    }
    if (ctx.md.cnt0 != (uint64_t) TEST_NUM_WRITES)
    {
        fprintf(stderr, "FAIL: cnt0 mismatch (%lu != %u)\n", (unsigned long) ctx.md.cnt0,
                TEST_NUM_WRITES);
        return 1;
    }

    return 0;
}
