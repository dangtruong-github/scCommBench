#define _XOPEN_SOURCE 700

#include <errno.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "kernels.h"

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
        snprintf(filepath, sizeof(filepath), "%s/mem_%d.csv", clean_dir, rank);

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

static double g_time_tracker_t0 = 0.0;

void time_tracker_init(int rank, const char *log_dir) {
    g_time_tracker_t0 = MPI_Wtime();
    if (!log_dir || log_dir[0] == '\0') return;

    char path[512];
    snprintf(path, sizeof(path), "%s/time_%d.csv", log_dir, rank);
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "[Rank %d] Warning: could not open %s for timing log\n", rank, path);
        return;
    }
    fprintf(fp, "rank,stage,iter,elapsed_sec,cum_sec\n");
    fclose(fp);
}

void time_tracker_log_iter(int rank, const char *log_dir, const char *stage, int iter, double elapsed_sec) {
    if (!log_dir || log_dir[0] == '\0') return;

    const double cum_sec = MPI_Wtime() - g_time_tracker_t0;
    char path[512];
    snprintf(path, sizeof(path), "%s/time_%d.csv", log_dir, rank);

    FILE *fp = fopen(path, "a");
    if (!fp) return;
    fprintf(fp, "%d,%s,%d,%.6f,%.6f\n", rank, stage, iter, elapsed_sec, cum_sec);
    fclose(fp);
}

void time_tracker_log(int rank, const char *log_dir, const char *stage, double elapsed_sec) {
    time_tracker_log_iter(rank, log_dir, stage, -1, elapsed_sec);
}

void time_tracker_finish(int rank, const char *log_dir, int world_size) {
    const double total_sec = MPI_Wtime() - g_time_tracker_t0;
    time_tracker_log(rank, log_dir, "09_total_run_split_n", total_sec);

    if (!log_dir || log_dir[0] == '\0') return;
    MPI_Barrier(MPI_COMM_WORLD);

    if (rank != 0) return;

    // Aggregate per-stage min / mean / max across ranks into time_summary.csv
    typedef struct {
        char   stage[128];
        int    iter;
        double min_sec;
        double max_sec;
        double sum_sec;
        int    min_rank;
        int    max_rank;
        int    count;
    } StageStat;

    size_t     cap   = 64;
    size_t     n_st  = 0;
    StageStat *stats = (StageStat *)calloc(cap, sizeof(StageStat));
    if (!stats) return;

    char path[512], line[256];
    for (int r = 0; r < world_size; ++r) {
        snprintf(path, sizeof(path), "%s/time_%d.csv", log_dir, r);
        FILE *fp = fopen(path, "r");
        if (!fp) continue;

        // Skip header
        if (!fgets(line, sizeof(line), fp)) {
            fclose(fp);
            continue;
        }

        int    row_rank = 0, iter = -1;
        char   stage[128];
        double elapsed = 0.0, cum = 0.0;

        while (fgets(line, sizeof(line), fp)) {
            if (sscanf(line, "%d,%127[^,],%d,%lf,%lf", &row_rank, stage, &iter, &elapsed, &cum) != 5) {
                continue;
            }

            size_t idx = n_st;
            for (size_t i = 0; i < n_st; ++i) {
                if (stats[i].iter == iter && strcmp(stats[i].stage, stage) == 0) {
                    idx = i;
                    break;
                }
            }

            if (idx == n_st) {
                if (n_st == cap) {
                    cap *= 2;
                    StageStat *tmp = (StageStat *)realloc(stats, cap * sizeof(StageStat));
                    if (!tmp) break;
                    stats = tmp;
                }
                snprintf(stats[n_st].stage, sizeof(stats[n_st].stage), "%s", stage);
                stats[n_st].iter     = iter;
                stats[n_st].min_sec  = elapsed;
                stats[n_st].max_sec  = elapsed;
                stats[n_st].sum_sec  = elapsed;
                stats[n_st].min_rank = row_rank;
                stats[n_st].max_rank = row_rank;
                stats[n_st].count    = 1;
                n_st++;
            } else {
                if (elapsed < stats[idx].min_sec) {
                    stats[idx].min_sec  = elapsed;
                    stats[idx].min_rank = row_rank;
                }
                if (elapsed > stats[idx].max_sec) {
                    stats[idx].max_sec  = elapsed;
                    stats[idx].max_rank = row_rank;
                }
                stats[idx].sum_sec += elapsed;
                stats[idx].count++;
            }
        }
        fclose(fp);
    }

    snprintf(path, sizeof(path), "%s/time_summary.csv", log_dir);
    FILE *out = fopen(path, "w");
    if (out) {
        fprintf(out, "stage,iter,min_sec,mean_sec,max_sec,min_rank,max_rank\n");
        for (size_t i = 0; i < n_st; ++i) {
            double mean = (stats[i].count > 0) ? (stats[i].sum_sec / stats[i].count) : 0.0;
            fprintf(out, "%s,%d,%.6f,%.6f,%.6f,%d,%d\n",
                    stats[i].stage, stats[i].iter,
                    stats[i].min_sec, mean, stats[i].max_sec,
                    stats[i].min_rank, stats[i].max_rank);
        }
        fclose(out);
    }

    free(stats);
}

int get_local_node_ranks(void) {
    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node_comm);
    int local_ranks = 1;
    MPI_Comm_size(node_comm, &local_ranks);
    MPI_Comm_free(&node_comm);

    return (local_ranks > 0) ? local_ranks : 1;
}

void local_csr_free(LocalCsrMatrix *mat) {
    if (!mat) return;
    if (mat->is_mmap) {
        if (mat->row_ptr && mat->row_ptr != MAP_FAILED && mat->row_ptr_bytes > 0) {
            munmap(mat->row_ptr, mat->row_ptr_bytes);
        }
        if (mat->col_ind && mat->col_ind != MAP_FAILED && mat->col_ind_bytes > 0) {
            munmap(mat->col_ind, mat->col_ind_bytes);
        }
        if (mat->values && mat->values != MAP_FAILED && mat->values_bytes > 0) {
            munmap(mat->values, mat->values_bytes);
        }
    } else {
        free(mat->row_ptr);
        free(mat->col_ind);
        free(mat->values);
    }
    memset(mat, 0, sizeof(*mat));
}

const char *get_scratch_dir(void) {
    const char *dir = getenv("TMPDIR");
    if (dir && dir[0] != '\0') return dir;
    dir = getenv("SCRATCH");
    if (dir && dir[0] != '\0') return dir;
    return "/tmp";
}

int write_all_bytes(int fd, const void *buf, size_t total_bytes) {
    size_t written = 0;
    const char *ptr = (const char *)buf;
    while (written < total_bytes) {
        ssize_t n = write(fd, ptr + written, total_bytes - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        written += (size_t)n;
    }
    return 0;
}

int open_unlinked_scratch_fd(const int rank, const char *tag, const char *prefix) {
    char tmpl[512];
    const char *scratch = get_scratch_dir();
    
    int n;

    if (rank > 0) {
        n = snprintf(tmpl, sizeof(tmpl), "%s/%s_r%d_%s_XXXXXX", scratch, prefix, rank, tag);
    } else {
        n = snprintf(tmpl, sizeof(tmpl), "%s/%s_%s_XXXXXX", scratch, prefix, tag);
    }
        
    if (n < 0 || (size_t)n >= sizeof(tmpl)) {
        return -1;
    }
    int fd = mkstemp(tmpl);
    if (fd >= 0) {
        unlink(tmpl);
    }
    return fd;
}

MKL_INT count_bed_row_nnz(
    const unsigned char *snp_ptr,
    const MKL_INT full_bytes,
    const int has_tail,
    const uint8_t tail_mask
) {
    MKL_INT nnz = 0;
    MKL_INT b   = 0;

#if defined(__GNUC__) || defined(__clang__)
    for (; full_bytes - b >= 8; b += 8) {
        uint64_t word;
        memcpy(&word, snp_ptr + b, sizeof(word));
        nnz += (MKL_INT)__builtin_popcountll(word & 0xAAAAAAAAAAAAAAAAULL);
    }
    for (; b < full_bytes; ++b) {
        nnz += (MKL_INT)__builtin_popcount((unsigned int)(snp_ptr[b] & 0xAAu));
    }
    if (has_tail) {
        nnz += (MKL_INT)__builtin_popcount((unsigned int)(snp_ptr[full_bytes] & tail_mask));
    }
#else
    static const uint8_t NNZ_LUT[16] = {
        0, 0, 1, 1, 0, 0, 1, 1,
        1, 1, 2, 2, 1, 1, 2, 2
    };
    for (; b < full_bytes; ++b) {
        uint8_t byte = snp_ptr[b];
        nnz += NNZ_LUT[byte & 0x0Fu] + NNZ_LUT[byte >> 4];
    }
    if (has_tail) {
        uint8_t byte = snp_ptr[full_bytes] & tail_mask;
        nnz += NNZ_LUT[byte & 0x0Fu] + NNZ_LUT[byte >> 4];
    }
#endif
    return nnz;
}

void decode_bed_row(
    const unsigned char *snp_ptr,
    const MKL_INT full_bytes,
    const int has_tail,
    const MKL_INT tail_base,
    const MKL_INT N,
    MKL_INT *col_ind,
    double *values,
    MKL_INT idx
) {
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT b = 0; b < full_bytes; ++b) {
        uint8_t byte = snp_ptr[b];
        if ((byte & 0xAAu) == 0) continue; // all 4 genotypes are 0.0

        MKL_INT i  = b * 4;
        uint8_t b0 = byte & 0x03;
        uint8_t b1 = (byte >> 2) & 0x03;
        uint8_t b2 = (byte >> 4) & 0x03;
        uint8_t b3 = (byte >> 6) & 0x03;

        if (b0 & 0x02) {
            col_ind[idx] = i;
            values[idx]  = GENO_LUT[b0];
            idx++;
        }
        if (b1 & 0x02) {
            col_ind[idx] = i + 1;
            values[idx]  = GENO_LUT[b1];
            idx++;
        }
        if (b2 & 0x02) {
            col_ind[idx] = i + 2;
            values[idx]  = GENO_LUT[b2];
            idx++;
        }
        if (b3 & 0x02) {
            col_ind[idx] = i + 3;
            values[idx]  = GENO_LUT[b3];
            idx++;
        }
    }

    if (has_tail) {
        uint8_t last_byte = snp_ptr[full_bytes];
        for (MKL_INT i = tail_base; i < N; ++i) {
            uint8_t bits = (last_byte >> ((i - tail_base) * 2)) & 0x03;
            if (bits & 0x02) {
                col_ind[idx] = i;
                values[idx]  = GENO_LUT[bits];
                idx++;
            }
        }
    }
}
