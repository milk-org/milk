// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_udp.c
 * @brief milk-procinfo-tlm: multicast socket and datagram packing (wire format v1)
 */

#include <arpa/inet.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "milkDebugTools.h" // CLOCK_MILK, as used for the ring timestamps (exec_start/exec_end)
#include "pinfoscan_udp.h"
#include "timeutils.h"

static unsigned char pinfoscan_udp_buf[PINFOSCAN_UDP_MAXDGRAM];

int pinfoscan_udp_open(const char *group, int port)
{
    struct sockaddr_in dst = { .sin_family = AF_INET, .sin_port = htons((uint16_t) port) };
    if (inet_pton(AF_INET, group, &dst.sin_addr) != 1)
    {
        return -1;
    }
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0)
    {
        return -1;
    }
    struct in_addr ifaddr;
    inet_pton(AF_INET, "127.0.0.1", &ifaddr);
    unsigned char loop = 1;
    unsigned char ttl  = 0;
    if (setsockopt(fd, IPPROTO_IP, IP_MULTICAST_IF, &ifaddr, sizeof(ifaddr)) != 0 ||
        setsockopt(fd, IPPROTO_IP, IP_MULTICAST_LOOP, &loop, sizeof(loop)) != 0 ||
        setsockopt(fd, IPPROTO_IP, IP_MULTICAST_TTL, &ttl, sizeof(ttl)) != 0 ||
        connect(fd, (const struct sockaddr *) &dst, sizeof(dst)) != 0)
    {
        close(fd);
        return -1;
    }
    return fd;
}

/** @brief Stamp *h, copy it to the start of the datagram buffer and send its first len bytes. */
static int pinfoscan_udp_send(int fd, pinfoscan_hdr_t *h, int type, size_t len)
{
    struct timespec t;
    clock_gettime(CLOCK_MILK, &t);
    h->magic     = PINFOSCAN_UDP_MAGIC;
    h->version   = PINFOSCAN_UDP_VERSION;
    h->type      = (uint16_t) type;
    h->t_scan_ns = timespec_to_ns(t);
    memcpy(pinfoscan_udp_buf, h, sizeof(*h));
    return (send(fd, pinfoscan_udp_buf, len, 0) == (ssize_t) len) ? 0 : -1;
}

int pinfoscan_udp_send_timing(int                          fd,
                              pinfoscan_hdr_t             *h,
                              const pinfoscan_row_t       *rows,
                              const pinfoscan_sched_row_t *sched)
{
    size_t         rowbytes   = (size_t) h->nrows * sizeof(pinfoscan_row_t);
    size_t         schedbytes = (size_t) h->nthreads * sizeof(pinfoscan_sched_row_t);
    unsigned char *w          = pinfoscan_udp_buf + sizeof(*h);

    memcpy(w, rows, rowbytes);
    memcpy(w + rowbytes, sched, schedbytes);
    return pinfoscan_udp_send(fd, h, PINFOSCAN_TYPE_TIMING, sizeof(*h) + rowbytes + schedbytes);
}

int pinfoscan_udp_send_irq(int      fd,
                           int      type,
                           uint64_t seq,
                           char (*names)[16],
                           const uint64_t *counts,
                           int             nlines,
                           int             ncpu)
{
    size_t countbytes = (size_t) ncpu * sizeof(uint64_t);
    int perdgram = (int) ((PINFOSCAN_UDP_MAXDGRAM - sizeof(pinfoscan_hdr_t)) / (16 + countbytes));
    int nchunks  = (nlines + perdgram - 1) / perdgram;
    int rc       = 0;

    for (int c = 0; c < nchunks; c++)
    {
        int first = c * perdgram;
        int n     = (nlines - first < perdgram) ? nlines - first : perdgram;

        pinfoscan_hdr_t h = { .slot       = (uint32_t) c,
                              .pid        = nchunks,
                              .seq        = seq,
                              .ring_first = (uint64_t) first,
                              .nrows      = (uint16_t) n,
                              .nthreads   = (uint16_t) ncpu };

        unsigned char *w = pinfoscan_udp_buf + sizeof(h);
        for (int l = first; l < first + n; l++)
        {
            memcpy(w, names[l], 16);
            w += 16;
            memcpy(w, &counts[(size_t) l * (size_t) ncpu], countbytes);
            w += countbytes;
        }
        if (pinfoscan_udp_send(fd, &h, type, (size_t) (w - pinfoscan_udp_buf)) != 0)
        {
            rc = -1;
        }
    }
    return rc;
}
