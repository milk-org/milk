// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_udp.h
 * @brief milk-procinfo-tlm: multicast socket and datagram packing (wire format v1)
 */

#ifndef PINFOSCAN_UDP_H
#define PINFOSCAN_UDP_H

#include <stdint.h>

#include "pinfoscan_proc.h"
#include "pinfoscan_ring.h"

#define PINFOSCAN_UDP_MAGIC 0x4D4C5450u // 'PTLM' read as little-endian bytes
#define PINFOSCAN_UDP_VERSION 1
#define PINFOSCAN_UDP_MAXDGRAM 65507

enum
{
    PINFOSCAN_TYPE_TIMING  = 1,
    PINFOSCAN_TYPE_IRQ     = 2,
    PINFOSCAN_TYPE_SOFTIRQ = 3
};

enum
{
    PINFOSCAN_FLAG_PARTIAL = 1,
    PINFOSCAN_FLAG_FINAL   = 2
};

/** @brief 64-byte datagram header (native little-endian, packed). */
typedef struct __attribute__((packed))
{
    uint32_t magic;
    uint16_t version;
    uint16_t type;
    uint32_t slot;          // pindex / IRQ: chunk index
    int32_t  pid;           // IRQ: nchunks
    uint64_t createtime_ns; // slot identity
    uint64_t seq;
    uint64_t ring_first; // IRQ: line_first
    uint64_t valid_mask;
    uint16_t nrows;
    uint16_t nthreads; // IRQ: ncpu
    uint16_t flags;
    uint16_t sched_mask;
    int64_t  t_scan_ns;
} pinfoscan_hdr_t;

_Static_assert(sizeof(pinfoscan_hdr_t) == 64, "pinfoscan_hdr_t must be 64 bytes");
_Static_assert(sizeof(pinfoscan_row_t) == 24, "TIMING row must be 24 bytes");

// a TIMING datagram always fits: no thread truncation needed
_Static_assert(sizeof(pinfoscan_hdr_t) + PINFOSCAN_HALF * sizeof(pinfoscan_row_t) +
                       PINFOSCAN_MAXTASK * sizeof(pinfoscan_sched_row_t) <=
                   PINFOSCAN_UDP_MAXDGRAM,
               "TIMING datagram must fit in one UDP datagram");

/**
 * @brief Open the host-only multicast sender (IF 127.0.0.1, loop on, TTL 0), connected to
 *        group:port. @return socket fd, -1 on error.
 */
int pinfoscan_udp_open(const char *group, int port);

/**
 * @brief Send one TIMING datagram: h->nrows timing rows then h->nthreads sched rows.
 *
 * The caller fills the identity/sequence/count fields of *h; magic, version, type and
 * t_scan_ns are stamped here. @return 0 ok, -1 send error.
 */
int pinfoscan_udp_send_timing(int                          fd,
                              pinfoscan_hdr_t             *h,
                              const pinfoscan_row_t       *rows,
                              const pinfoscan_sched_row_t *sched);

/**
 * @brief Send IRQ or SOFTIRQ lines (name[16] + u64 count[ncpu]) in as few datagrams as possible,
 *        whole lines per datagram. @return 0 ok, -1 send error.
 */
int pinfoscan_udp_send_irq(int      fd,
                           int      type,
                           uint64_t seq,
                           char (*names)[16],
                           const uint64_t *counts,
                           int             nlines,
                           int             ncpu);

#endif // PINFOSCAN_UDP_H
