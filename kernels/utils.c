#define _XOPEN_SOURCE 700

#include <errno.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

static FILE  *g_mem_log         = NULL;
static double g_mem_t0          = 0.0;
static bool   g_mem_started     = false;
static int    g_cur_rank        = -1;
static char   g_cur_folder[512] = {0};

static int ensure_dir_exists(const char *path) {
    if (!path || !*path) return 0;

    char tmp[512];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;

    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }

    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

void read_proc_mem_kb(long *rss_kb, long *hwm_kb) {
    if (rss_kb) *rss_kb = -1;
    if (hwm_kb) *hwm_kb = -1;

    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return;

    char line[256];
    long rss = -1, hwm = -1;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", &rss);
        } else if (strncmp(line, "VmHWM:", 6) == 0) {
            sscanf(line + 6, "%ld", &hwm);
        }
        if (rss != -1 && hwm != -1) break;
    }
    fclose(fp);

    if (rss_kb) *rss_kb = rss;
    if (hwm_kb) *hwm_kb = hwm;
}

void mem_tracker_log(int rank, const char *folder, const char *stage) {
    const char *dir = (folder && *folder) ? folder : ".";

    if (!g_mem_started) {
        g_mem_t0      = MPI_Wtime();
        g_mem_started = true;
    }

    // Lazily create directory and open <folder>/out_<rank>.log on first call
    if (!g_mem_log || g_cur_rank != rank || strcmp(g_cur_folder, dir) != 0) {
        if (g_mem_log) {
            fclose(g_mem_log);
            g_mem_log = NULL;
        }

        if (ensure_dir_exists(dir) != 0) {
            fprintf(stderr, "[Rank %d] Failed to create directory '%s': %s\n",
                    rank, dir, strerror(errno));
            return;
        }

        char clean_dir[512];
        snprintf(clean_dir, sizeof(clean_dir), "%s", dir);
        size_t len = strlen(clean_dir);
        while (len > 1 && clean_dir[len - 1] == '/') {
            clean_dir[--len] = '\0';
        }

        char filepath[600];
        snprintf(filepath, sizeof(filepath), "%s/out_%d.log", clean_dir, rank);

        g_mem_log = fopen(filepath, "w");
        if (!g_mem_log) {
            fprintf(stderr, "[Rank %d] Failed to open '%s': %s\n",
                    rank, filepath, strerror(errno));
            return;
        }

        g_cur_rank = rank;
        snprintf(g_cur_folder, sizeof(g_cur_folder), "%s", dir);
        fprintf(g_mem_log, "time_s,stage,rss_mb,hwm_mb\n");
    }

    long rss_kb = 0, hwm_kb = 0;
    read_proc_mem_kb(&rss_kb, &hwm_kb);

    fprintf(g_mem_log, "%.4f,%s,%.2f,%.2f\n",
            MPI_Wtime() - g_mem_t0,
            stage ? stage : "unknown",
            rss_kb / 1024.0,
            hwm_kb / 1024.0);
    fflush(g_mem_log);
}

void mem_tracker_log_iter(int rank, const char *folder, const char *prefix, int iter) {
    char stage[64];
    snprintf(stage, sizeof(stage), "%s_%d", prefix ? prefix : "iter", iter);
    mem_tracker_log(rank, folder, stage);
}

void mem_tracker_finish(int rank, const char *folder, int world_size) {
    mem_tracker_log(rank, folder, "09_end_after_free");
    if (g_mem_log) {
        fclose(g_mem_log);
        g_mem_log = NULL;
    }
    g_mem_started = false;

    long local_rss_kb = 0, local_hwm_kb = 0;
    read_proc_mem_kb(&local_rss_kb, &local_hwm_kb);

    long max_hwm_kb = 0, sum_hwm_kb = 0;
    MPI_Reduce(&local_hwm_kb, &max_hwm_kb, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_hwm_kb, &sum_hwm_kb, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== Memory Summary (VmHWM across %d ranks) ===\n", world_size);
        printf("Max peak RSS (single rank): %.2f MB\n", max_hwm_kb / 1024.0);
        printf("Total peak RSS (all ranks): %.2f MB\n\n", sum_hwm_kb / 1024.0);
    }
}
