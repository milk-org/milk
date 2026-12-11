// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file pinfoscan_proc.c
 * @brief /proc readers (per-thread scheduling stats, IRQ counters) with held file descriptors
 */

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pinfoscan_proc.h"

/** @brief Open /proc/<pid>/task/<tid>/<leaf> read-only; -1 on failure. */
static int pinfoscan_open_task_file(pid_t pid, pid_t tid, const char *leaf)
{
    char path[96];
    snprintf(path, sizeof(path), "/proc/%d/task/%d/%s", (int) pid, (int) tid, leaf);
    return open(path, O_RDONLY | O_CLOEXEC);
}

static void pinfoscan_close_task(pinfoscan_task_t *t)
{
    if (t->fd_schedstat >= 0)
    {
        close(t->fd_schedstat);
    }
    if (t->fd_stat >= 0)
    {
        close(t->fd_stat);
    }
    if (t->fd_status >= 0)
    {
        close(t->fd_status);
    }
    t->fd_schedstat = t->fd_stat = t->fd_status = -1;
}

/** @brief Open the fds needed by mask for tid; 0 ok, -1 (nothing left open) on failure. */
static int pinfoscan_open_task(pinfoscan_proc_t *pp, pid_t tid, pinfoscan_task_t *t)
{
    t->tid          = tid;
    t->fd_schedstat = t->fd_stat = t->fd_status = -1;
    int ok                                      = 1;
    if (pp->mask & PINFOSCAN_SCHED_SCHEDSTAT)
    {
        t->fd_schedstat = pinfoscan_open_task_file(pp->pid, tid, "schedstat");
        ok &= (t->fd_schedstat >= 0);
    }
    if (ok && (pp->mask & PINFOSCAN_SCHED_CPU))
    {
        t->fd_stat = pinfoscan_open_task_file(pp->pid, tid, "stat");
        ok &= (t->fd_stat >= 0);
    }
    if (ok && (pp->mask & PINFOSCAN_SCHED_CTXSW))
    {
        t->fd_status = pinfoscan_open_task_file(pp->pid, tid, "status");
        ok &= (t->fd_status >= 0);
    }
    if (!ok)
    {
        pinfoscan_close_task(t);
        return -1;
    }
    return 0;
}

/** @brief List tids of pp->pid into tids[]; returns count, -1 if the task dir cannot be opened. */
static int pinfoscan_list_tids(pid_t pid, pid_t *tids, int max)
{
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/task", (int) pid);
    DIR *d = opendir(path);
    if (d == NULL)
    {
        return -1;
    }
    int            n = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL && n < max)
    {
        int tid = atoi(e->d_name);
        if (tid > 0)
        {
            tids[n++] = (pid_t) tid;
        }
    }
    closedir(d);
    return n;
}

int pinfoscan_proc_open(pinfoscan_proc_t *pp, pid_t pid, int mask)
{
    pp->pid   = pid;
    pp->mask  = mask;
    pp->ntask = 0;
    return pinfoscan_proc_refresh(pp);
}

int pinfoscan_proc_refresh(pinfoscan_proc_t *pp)
{
    pid_t tids[PINFOSCAN_MAXTASK];
    char  seen[PINFOSCAN_MAXTASK] = { 0 };

    int n = pinfoscan_list_tids(pp->pid, tids, PINFOSCAN_MAXTASK);
    if (n < 0)
    {
        return -1;
    }

    // keep existing tasks still present (compacting), close the others
    int w = 0;
    for (int i = 0; i < pp->ntask; i++)
    {
        int found = -1;
        for (int k = 0; k < n; k++)
        {
            if (tids[k] == pp->task[i].tid)
            {
                found = k;
                break;
            }
        }
        if (found >= 0)
        {
            seen[found]   = 1;
            pp->task[w++] = pp->task[i];
        }
        else
        {
            pinfoscan_close_task(&pp->task[i]);
        }
    }
    pp->ntask = w;

    // open new tasks
    for (int k = 0; k < n && pp->ntask < PINFOSCAN_MAXTASK; k++)
    {
        if (!seen[k] && pinfoscan_open_task(pp, tids[k], &pp->task[pp->ntask]) == 0)
        {
            pp->ntask++;
        }
    }
    return 0;
}

void pinfoscan_proc_close(pinfoscan_proc_t *pp)
{
    for (int i = 0; i < pp->ntask; i++)
    {
        pinfoscan_close_task(&pp->task[i]);
    }
    pp->ntask = 0;
}

/** @brief Parse unsigned decimal at *s, advance *s past it; returns 0 if no digit. */
static int pinfoscan_parse_u64(const char **s, const char *end, uint64_t *v)
{
    const char *p = *s;
    while (p < end && (*p == ' ' || *p == '\t'))
    {
        p++;
    }
    if (p >= end || *p < '0' || *p > '9')
    {
        return 0;
    }
    uint64_t x = 0;
    while (p < end && *p >= '0' && *p <= '9')
    {
        x = x * 10 + (uint64_t) (*p - '0');
        p++;
    }
    *s = p;
    *v = x;
    return 1;
}

/** @brief pread fd at 0 into buf (NUL-terminated); returns length, <= 0 on failure. */
static ssize_t pinfoscan_pread0(int fd, char *buf, size_t size)
{
    ssize_t r;
    do
    {
        r = pread(fd, buf, size - 1, 0);
    } while (r < 0 && errno == EINTR);
    if (r > 0)
    {
        buf[r] = '\0';
    }
    return r;
}

/** @brief schedstat: "run_ns wait_ns nslices". */
static int pinfoscan_read_schedstat(int fd, pinfoscan_sched_row_t *row)
{
    char    buf[128];
    ssize_t r = pinfoscan_pread0(fd, buf, sizeof(buf));
    if (r <= 0)
    {
        return -1;
    }
    const char *s = buf, *end = buf + r;
    if (!pinfoscan_parse_u64(&s, end, &row->run_ns) ||
        !pinfoscan_parse_u64(&s, end, &row->wait_ns) ||
        !pinfoscan_parse_u64(&s, end, &row->nslices))
    {
        return -1;
    }
    return 0;
}

/** @brief stat: field 39 (processor); fields counted after the last ')' (token after it = field 3). */
static int pinfoscan_read_stat_cpu(int fd, int32_t *cpu)
{
    char    buf[2048];
    ssize_t r = pinfoscan_pread0(fd, buf, sizeof(buf));
    if (r <= 0)
    {
        return -1;
    }
    const char *p = strrchr(buf, ')');
    if (p == NULL)
    {
        return -1;
    }
    p++;
    const char *end = buf + r;
    // skip fields 3..38 (36 tokens), then parse field 39
    for (int f = 3; f < 39; f++)
    {
        while (p < end && *p == ' ')
        {
            p++;
        }
        while (p < end && *p != ' ')
        {
            p++;
        }
    }
    uint64_t v;
    if (!pinfoscan_parse_u64(&p, end, &v))
    {
        return -1;
    }
    *cpu = (int32_t) v;
    return 0;
}

/** @brief status: voluntary_ctxt_switches / nonvoluntary_ctxt_switches (line-anchored). */
static int pinfoscan_read_status_ctxsw(int fd, pinfoscan_sched_row_t *row)
{
    char    buf[4096];
    ssize_t r = pinfoscan_pread0(fd, buf, sizeof(buf));
    if (r <= 0)
    {
        return -1;
    }
    static const char key_v[]  = "voluntary_ctxt_switches:";
    static const char key_nv[] = "nonvoluntary_ctxt_switches:";
    int               got      = 0;
    const char       *end      = buf + r;
    for (const char *line = buf; line < end;)
    {
        const char *s   = NULL;
        uint64_t   *dst = NULL;
        if (strncmp(line, key_v, sizeof(key_v) - 1) == 0)
        {
            s   = line + sizeof(key_v) - 1;
            dst = &row->ctxsw_vol;
        }
        else if (strncmp(line, key_nv, sizeof(key_nv) - 1) == 0)
        {
            s   = line + sizeof(key_nv) - 1;
            dst = &row->ctxsw_nonvol;
        }
        if (dst != NULL && pinfoscan_parse_u64(&s, end, dst))
        {
            got++;
        }
        const char *nl = memchr(line, '\n', (size_t) (end - line));
        if (nl == NULL)
        {
            break;
        }
        line = nl + 1;
    }
    return (got == 2) ? 0 : -1;
}

int pinfoscan_proc_read(pinfoscan_proc_t *pp, pinfoscan_sched_row_t *rows, int maxrows)
{
    int nrows = 0;
    int w     = 0;
    for (int i = 0; i < pp->ntask; i++)
    {
        pinfoscan_task_t *t = &pp->task[i];
        if (nrows >= maxrows) // no room: keep unread
        {
            pp->task[w++] = *t;
            continue;
        }
        pinfoscan_sched_row_t row;
        row.tid          = (int32_t) t->tid;
        row.cpu          = -1;
        row.run_ns       = UINT64_MAX;
        row.wait_ns      = UINT64_MAX;
        row.nslices      = UINT64_MAX;
        row.ctxsw_vol    = UINT64_MAX;
        row.ctxsw_nonvol = UINT64_MAX;

        int ok = 1;
        if (t->fd_schedstat >= 0)
        {
            ok &= (pinfoscan_read_schedstat(t->fd_schedstat, &row) == 0);
        }
        if (ok && t->fd_stat >= 0)
        {
            ok &= (pinfoscan_read_stat_cpu(t->fd_stat, &row.cpu) == 0);
        }
        if (ok && t->fd_status >= 0)
        {
            ok &= (pinfoscan_read_status_ctxsw(t->fd_status, &row) == 0);
        }
        if (ok)
        {
            rows[nrows++] = row;
            pp->task[w++] = *t;
        }
        else
        {
            pinfoscan_close_task(t);
        }
    }
    pp->ntask = w;
    return nrows;
}

int pinfoscan_irq_read(int fd,
                       char (*names)[16],
                       uint64_t *counts,
                       int       maxlines,
                       int       maxcpu,
                       int      *ncpu)
{
    size_t size = 65536;
    char  *buf  = malloc(size);
    if (buf == NULL)
    {
        return -1;
    }
    // seq_file returns at most ~one page per read: accumulate until EOF
    ssize_t r = 0;
    for (;;)
    {
        if ((size_t) r + 1 >= size)
        {
            size *= 2;
            char *nb = realloc(buf, size);
            if (nb == NULL)
            {
                free(buf);
                return -1;
            }
            buf = nb;
        }
        ssize_t k;
        do
        {
            k = pread(fd, buf + r, size - 1 - (size_t) r, r);
        } while (k < 0 && errno == EINTR);
        if (k < 0)
        {
            free(buf);
            return -1;
        }
        if (k == 0)
        {
            break;
        }
        r += k;
    }
    buf[r] = '\0';

    // header: count "CPUn" tokens
    char *nl = strchr(buf, '\n');
    if (nl == NULL)
    {
        free(buf);
        return -1;
    }
    int nc = 0;
    for (const char *p = buf; p < nl;)
    {
        while (p < nl && *p == ' ')
        {
            p++;
        }
        if (p < nl)
        {
            nc++;
        }
        while (p < nl && *p != ' ')
        {
            p++;
        }
    }
    if (nc > maxcpu)
    {
        nc = maxcpu;
    }
    *ncpu = nc;

    int         nl_out = 0;
    const char *end    = buf + r;
    for (const char *line = nl + 1; line < end && nl_out < maxlines;)
    {
        const char *eol = memchr(line, '\n', (size_t) (end - line));
        if (eol == NULL)
        {
            eol = end;
        }
        const char *p = line;
        while (p < eol && *p == ' ')
        {
            p++;
        }
        const char *colon = memchr(p, ':', (size_t) (eol - p));
        if (colon != NULL)
        {
            size_t len = (size_t) (colon - p);
            if (len > 15)
            {
                len = 15;
            }
            memcpy(names[nl_out], p, len);
            names[nl_out][len] = '\0';

            uint64_t   *row = counts + (size_t) nl_out * (size_t) nc;
            const char *s   = colon + 1;
            int         c   = 0;
            for (; c < nc; c++)
            {
                if (!pinfoscan_parse_u64(&s, eol, &row[c]))
                {
                    break;
                }
            }
            for (; c < nc; c++)
            {
                row[c] = 0;
            }
            nl_out++;
        }
        line = eol + 1;
    }
    free(buf);
    return nl_out;
}
