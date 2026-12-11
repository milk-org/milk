// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file milk-procinfo-tlm.c
 * @brief Publish processinfo timing telemetry as UDP multicast datagrams
 *
 * Woken by the pinfolist doorbell (one notification per PROCESSINFO_NBtimer/2 entries of any
 * pinfo), reads the new timing rows (and optional /proc scheduling stats) and multicasts them.
 */

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "milk_help.h"
#include "pinfoscan_proc.h"
#include "pinfoscan_ring.h"
#include "pinfoscan_slot.h"
#include "pinfoscan_udp.h"
#include "processinfo_futex.h"
#include "timeutils.h"

#define PTL_DESC "publish processinfo timing telemetry over UDP multicast"
#define PTL_DESC_LONG                                                           \
    "Wait on the processinfo doorbell and multicast, per process, the newest\n" \
    "timing-ring rows (datagram format v1), optionally with per-thread\n"       \
    "scheduling stats and IRQ/softirq counters read from /proc.\n"              \
    "Host-only: multicast TTL 0 on 127.0.0.1."

static void print_help(const char *progname, int mh_color)
{
    milk_help_banner(progname, PTL_DESC, mh_color);
    milk_help_section("Usage", mh_color);
    printf("  %s%s%s %s--mcast GROUP:PORT%s [%s--sched=LIST%s] [%s--timeout-ms N%s]\n\n",
           mh_color ? MH_CMD : "", progname, mh_color ? MH_RST : "", mh_color ? MH_OPT : "",
           mh_color ? MH_RST : "", mh_color ? MH_OPT : "", mh_color ? MH_RST : "",
           mh_color ? MH_OPT : "", mh_color ? MH_RST : "");
    milk_help_section("Description", mh_color);
    printf("  %s\n\n", PTL_DESC_LONG);
    milk_help_section("Options", mh_color);
    printf("  %s%-25s%s %s\n", mh_color ? MH_OPT : "", "--mcast GROUP:PORT", mh_color ? MH_RST : "",
           "Multicast destination (default 239.255.0.1:5555)");
    printf("  %s%-25s%s %s\n", mh_color ? MH_OPT : "", "--sched=LIST", mh_color ? MH_RST : "",
           "Comma list of schedstat,ctxsw,cpu,irq (default: none)");
    printf("  %s%-25s%s %s\n", mh_color ? MH_OPT : "", "--timeout-ms N", mh_color ? MH_RST : "",
           "Tick period: partial rows, discovery, /proc refresh (default 100)");
    printf("  %s%-25s%s %s\n", mh_color ? MH_OPT : "", "-h, --help", mh_color ? MH_RST : "",
           "Show this help and exit");
    printf("  %s%-25s%s %s\n", mh_color ? MH_OPT : "", "-h1, --help-oneline",
           mh_color ? MH_RST : "", "One-line description and exit");
    printf("  %s%-25s%s %s\n", mh_color ? MH_OPT : "", "-h2, --help-description",
           mh_color ? MH_RST : "", "Verbose description and exit");
    printf("  %s%-25s%s %s\n\n", mh_color ? MH_OPT : "", "-hm, --help-mono", mh_color ? MH_RST : "",
           "Full help, no ANSI color");
    milk_help_section("Examples", mh_color);
    printf("  %s$ milk-procinfo-tlm --mcast 239.255.0.1:5555 --sched=schedstat,ctxsw,irq%s\n\n",
           mh_color ? MH_CMD : "", mh_color ? MH_RST : "");
    const char *see_also[] = { "milk-procinfo-list:list processinfo shared-memory entries" };
    milk_help_see_also(see_also, 1, mh_color);
}

static volatile sig_atomic_t stop_flag = 0;

static void on_signal(int sig)
{
    (void) sig;
    stop_flag = 1;
}

typedef struct
{
    pinfoscan_slot_t slot; // in use when slot.pinfo != NULL
    uint32_t n_seen;       // last tlm_futex handled: entries below n_seen * PINFOSCAN_HALF are sent
    uint64_t partial_hi, seq;
    pinfoscan_proc_t proc;
    int              proc_open;
} tlm_slot_t;

static tlm_slot_t *slots;       // indexed by pindex
static long        hiwater = 0; // slots[0..hiwater) may be in use

static int                   sched_mask = 0; // per-thread sources (PINFOSCAN_SCHED_*)
static int                   udp_fd;
static pinfoscan_sched_row_t sched_rows[PINFOSCAN_MAXTASK];

static const struct
{
    const char *name;
    int         bit;
} sched_src[] = { { "schedstat", PINFOSCAN_SCHED_SCHEDSTAT },
                  { "ctxsw", PINFOSCAN_SCHED_CTXSW },
                  { "cpu", PINFOSCAN_SCHED_CPU } };
#define NB_SCHED_SRC (sizeof(sched_src) / sizeof(sched_src[0]))

static struct
{
    const char *path;
    int         type;
    int         fd; // -1: not published
    uint64_t    seq;
} irq_src[] = { { "/proc/interrupts", PINFOSCAN_TYPE_IRQ, -1, 0 },
                { "/proc/softirqs", PINFOSCAN_TYPE_SOFTIRQ, -1, 0 } };
#define NB_IRQ_SRC (sizeof(irq_src) / sizeof(irq_src[0]))

/** @brief Send TIMING for ring entries [first, end) (at most PINFOSCAN_HALF; end <= first: no rows) */
static void slot_send(tlm_slot_t *s, uint64_t first, uint64_t end, uint32_t futexval, int flags)
{
    pinfoscan_row_t rows[PINFOSCAN_HALF];
    uint64_t        valid_mask = 0;

    int n = 0;
    if (end > first)
    {
        n = pinfoscan_ring_copy(s->slot.pinfo, first, end - 1, futexval, rows, &valid_mask);
    }
    if (n < 0) // producer may have lapped the copy: nothing trustworthy to send
    {
        return;
    }
    int nthr = s->proc_open ? pinfoscan_proc_read(&s->proc, sched_rows, PINFOSCAN_MAXTASK) : 0;

    pinfoscan_hdr_t h = { .slot          = (uint32_t) s->slot.pindex,
                          .pid           = s->slot.pid,
                          .createtime_ns = (uint64_t) s->slot.createtime_ns,
                          .seq           = s->seq,
                          .ring_first    = first,
                          .valid_mask    = valid_mask,
                          .nrows         = (uint16_t) n,
                          .nthreads      = (uint16_t) nthr,
                          .flags         = (uint16_t) flags,
                          .sched_mask    = (uint16_t) sched_mask };
    pinfoscan_udp_send_timing(udp_fd, &h, rows, sched_rows);
    s->seq++; // only sent datagrams consume a seq: a seq gap means UDP loss
}

static void slot_drop(tlm_slot_t *s)
{
    if (s->proc_open)
    {
        pinfoscan_proc_close(&s->proc);
    }
    pinfoscan_slot_close(&s->slot);
}

static void discover(const PROCESSINFOLIST *list)
{
    for (long i = 0; i < PROCESSINFOLISTSIZE; i++)
    {
        // active is tested first: slots[i] is only touched (paged in) for active entries
        if (list->active[i] != 1 || slots[i].slot.pinfo != NULL)
        {
            continue;
        }
        // a dead process may stay active in the list: do not rediscover it
        if (kill(list->PIDarray[i], 0) == -1 && errno == ESRCH)
        {
            continue;
        }
        tlm_slot_t *s = &slots[i];
        if (pinfoscan_slot_open(list, i, &s->slot) != 0)
        {
            continue;
        }
        if (s->slot.pinfo->MeasureTiming == 0)
        {
            pinfoscan_slot_close(&s->slot);
            continue;
        }
        pinfoscan_snap_t snap;
        pinfoscan_snap_read(s->slot.pinfo, &snap);
        s->n_seen     = snap.futexval;
        s->partial_hi = (uint64_t) snap.futexval * PINFOSCAN_HALF;
        s->seq        = 0;
        s->proc_open =
            (sched_mask != 0 && pinfoscan_proc_open(&s->proc, s->slot.pid, sched_mask) == 0);
        if (i >= hiwater)
        {
            hiwater = i + 1;
        }
    }
}

static void send_irq_all(void)
{
    enum
    {
        MAXLINES = 1024,
        MAXCPU   = 512
    };
    static char     names[MAXLINES][16];
    static uint64_t counts[(size_t) MAXLINES * MAXCPU];

    for (size_t k = 0; k < NB_IRQ_SRC; k++)
    {
        int ncpu;
        int nl;
        if (irq_src[k].fd >= 0 &&
            (nl = pinfoscan_irq_read(irq_src[k].fd, names, counts, MAXLINES, MAXCPU, &ncpu)) > 0)
        {
            pinfoscan_udp_send_irq(udp_fd, irq_src[k].type, irq_src[k].seq++, names, counts, nl,
                                   ncpu);
        }
    }
}

static int64_t mono_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return timespec_to_ns(t);
}

int main(int argc, char *argv[])
{
    int action = milk_help_init(argc, argv, PTL_DESC, PTL_DESC_LONG);
    if (action == MH_ACTION_H1 || action == MH_ACTION_H2)
    {
        return 0;
    }
    int mh_color = (action == MH_ACTION_HELP);
    if (action == MH_ACTION_HELP || action == MH_ACTION_MONO)
    {
        print_help(argv[0], mh_color);
        return 0;
    }

    char group[64]  = "239.255.0.1";
    int  port       = 5555;
    int  timeout_ms = 100;
    int  want_irq   = 0;

    static struct option long_options[] = { { "help", no_argument, 0, 'h' },
                                            { "mcast", required_argument, 0, 'm' },
                                            { "sched", required_argument, 0, 's' },
                                            { "timeout-ms", required_argument, 0, 't' },
                                            { 0, 0, 0, 0 } };
    int                  opt;
    while ((opt = getopt_long(argc, argv, "h", long_options, NULL)) != -1)
    {
        switch (opt)
        {
        case 'h':
            break; /* handled above */
        case 'm':
        {
            char *colon = strrchr(optarg, ':');
            if (colon == NULL || colon == optarg || (size_t) (colon - optarg) >= sizeof(group))
            {
                fprintf(stderr, "ERROR: --mcast expects GROUP:PORT\n");
                return 1;
            }
            snprintf(group, sizeof(group), "%.*s", (int) (colon - optarg), optarg);
            port = atoi(colon + 1);
            break;
        }
        case 's':
            for (char *tok = strtok(optarg, ","); tok != NULL; tok = strtok(NULL, ","))
            {
                if (strcmp(tok, "irq") == 0)
                {
                    want_irq = 1;
                    continue;
                }
                size_t k = 0;
                while (k < NB_SCHED_SRC && strcmp(tok, sched_src[k].name) != 0)
                {
                    k++;
                }
                if (k == NB_SCHED_SRC)
                {
                    fprintf(stderr, "ERROR: unknown --sched source '%s'\n", tok);
                    return 1;
                }
                sched_mask |= sched_src[k].bit;
            }
            break;
        case 't':
            timeout_ms = atoi(optarg);
            break;
        default:
            printf("\n\033[1;31mERROR\033[0m invalid option\n\n");
            print_help(argv[0], 1);
            return 1;
        }
    }
    if (port < 1 || port > 65535 || timeout_ms < 1)
    {
        fprintf(stderr, "ERROR: invalid --mcast port or --timeout-ms\n");
        return 1;
    }

    struct sigaction sa = { .sa_handler = on_signal };
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    udp_fd = pinfoscan_udp_open(group, port);
    if (udp_fd < 0)
    {
        fprintf(stderr, "ERROR: cannot open multicast socket for %s:%d\n", group, port);
        return 1;
    }
    int              listfd;
    PROCESSINFOLIST *list = pinfoscan_list_link(&listfd);
    if (list == NULL)
    {
        fprintf(stderr, "ERROR: cannot link processinfo list\n");
        return 1;
    }
    slots = calloc(PROCESSINFOLISTSIZE, sizeof(tlm_slot_t));
    if (slots == NULL)
    {
        return 1;
    }

    for (size_t k = 0; want_irq && k < NB_IRQ_SRC; k++)
    {
        irq_src[k].fd = open(irq_src[k].path, O_RDONLY);
    }

    int64_t period_ns = (int64_t) timeout_ms * 1000000LL;
    int64_t t_tick    = mono_ns();
    discover(list);

    while (!stop_flag)
    {
        uint32_t v = __atomic_load_n(&list->doorbell, __ATOMIC_ACQUIRE);

        for (long i = 0; i < hiwater; i++)
        {
            tlm_slot_t *s = &slots[i];
            if (s->slot.pinfo == NULL)
            {
                continue;
            }
            pinfoscan_snap_t snap;
            pinfoscan_snap_read(s->slot.pinfo, &snap);
            if (snap.futexval == s->n_seen)
            {
                continue;
            }
            // the half ending at the notified position (older unsent halves are a gap)
            slot_send(s, snap.pos + 1 - PINFOSCAN_HALF, snap.pos + 1, snap.futexval, 0);
            s->n_seen     = snap.futexval;
            s->partial_hi = snap.pos + 1;
        }

        int64_t remain = t_tick + period_ns - mono_ns();
        if (remain > 0)
        {
            struct timespec to = ns_to_timespec(remain);
            processinfo_futex_wait(&list->doorbell, v, &to);
            if (mono_ns() - t_tick < period_ns)
            {
                continue;
            }
        }

        // timeout tick
        t_tick = mono_ns();
        for (long i = 0; i < hiwater; i++)
        {
            tlm_slot_t *s = &slots[i];
            if (s->slot.pinfo == NULL)
            {
                continue;
            }
            uint64_t cur    = (uint64_t) s->n_seen * PINFOSCAN_HALF;
            uint64_t p_live = pinfoscan_live_pos(s->slot.pinfo, cur);
            if (pinfoscan_slot_stale(list, &s->slot))
            {
                int flags = PINFOSCAN_FLAG_FINAL;
                if (p_live > cur)
                {
                    flags |= PINFOSCAN_FLAG_PARTIAL;
                }
                slot_send(s, cur, p_live, s->n_seen, flags);
                slot_drop(s);
                continue;
            }
            if (p_live > s->partial_hi) // partial_hi >= cur
            {
                slot_send(s, cur, p_live, s->n_seen, PINFOSCAN_FLAG_PARTIAL);
                s->partial_hi = p_live;
            }
            if (s->proc_open)
            {
                pinfoscan_proc_refresh(&s->proc);
            }
        }
        discover(list);
        send_irq_all();
    }

    for (long i = 0; i < hiwater; i++)
    {
        if (slots[i].slot.pinfo != NULL)
        {
            slot_drop(&slots[i]);
        }
    }
    free(slots);
    pinfoscan_list_close(list, listfd);
    close(udp_fd);
    return 0;
}
