#define _XOPEN_SOURCE 700

#include "../kernels.h"
#include "utils.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * Internal Data Structures & Low-RAM Utilities
 * ============================================================================ */

typedef struct {
    MKL_INT  rows;
    MKL_INT  cols;
    MKL_INT  nnz;
    MKL_INT *row_ptr;       /* length rows + 1 */
    MKL_INT *col_ind;       /* length max(nnz, 1) */
    double  *values;        /* length max(nnz, 1) */
    int      is_mmap;       /* 0 = heap (free), 1 = disk-backed mmap (munmap) */
    size_t   row_ptr_bytes;
    size_t   col_ind_bytes;
    size_t   values_bytes;
} CsrMatrix;

static void csr_free(CsrMatrix *mat) {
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

static int write_all_bytes(int fd, const void *buf, size_t total_bytes) {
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

static const char *get_scratch_dir(void) {
    const char *dir = getenv("TMPDIR");
    if (dir && dir[0] != '\0') return dir;
    dir = getenv("SCRATCH");
    if (dir && dir[0] != '\0') return dir;
    return "/tmp";
}

static int open_unlinked_scratch_fd(const char *tag) {
    char tmpl[512];
    const char *scratch = get_scratch_dir();
    int n = snprintf(tmpl, sizeof(tmpl), "%s/plink_dual_%s_XXXXXX", scratch, tag);
    if (n < 0 || (size_t)n >= sizeof(tmpl)) {
        return -1;
    }
    int fd = mkstemp(tmpl);
    if (fd >= 0) {
        unlink(tmpl); /* Automatically reclaims disk space on close/munmap */
    }
    return fd;
}

static inline int64_t lower_bound_mkl(
    const MKL_INT *arr, int64_t lo, int64_t hi, MKL_INT target
) {
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/* ============================================================================
 * 1A. Build X^T (M x N) Sequentially from PLINK .bed
 * ============================================================================ */

static int build_xt_from_bed(
    const unsigned char *raw_buf, void *mapped_base, const size_t map_len,
    const MKL_INT N, const MKL_INT M, const int64_t total_nnz_64,
    const bool use_heap_xt, const char *log_dir, CsrMatrix *out_xt
) {
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer step_timer;
    cpu_timer_init(&step_timer, "Load Pass 2 Xt CSR");

#ifdef POSIX_MADV_SEQUENTIAL
    posix_madvise(mapped_base, map_len, POSIX_MADV_SEQUENTIAL);
#endif

    const MKL_INT total_nnz       = (MKL_INT)total_nnz_64;
    const size_t  nnz_alloc_elems = (total_nnz_64 > 0) ? (size_t)total_nnz_64 : 1;
    const size_t  row_ptr_bytes   = ((size_t)M + 1) * sizeof(MKL_INT);
    const size_t  col_ind_bytes   = nnz_alloc_elems * sizeof(MKL_INT);
    const size_t  values_bytes    = nnz_alloc_elems * sizeof(double);

    const size_t  bytes_per_snp   = ((size_t)N + 3) / 4;
    const MKL_INT full_bytes      = N / 4;
    const MKL_INT tail_base       = full_bytes * 4;
    const size_t  evict_stride    = 64ULL * 1024ULL * 1024ULL;
    size_t        last_evicted    = 0;

    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    if (use_heap_xt) {
        MKL_INT *row_ptr = (MKL_INT *)malloc(row_ptr_bytes);
        MKL_INT *col_ind = (MKL_INT *)malloc(col_ind_bytes);
        double  *values  = (double *)malloc(values_bytes);

        if (!row_ptr || !col_ind || !values) {
            free(row_ptr);
            free(col_ind);
            free(values);
            cpu_timer_destroy(&step_timer);
            return -4;
        }

        if (total_nnz_64 == 0) {
            col_ind[0] = 0;
            values[0]  = 0.0;
        }

        MKL_INT write_idx = 0;
        row_ptr[0] = 0;

        for (MKL_INT j = 0; j < M; ++j) {
            const size_t snp_off = (size_t)j * bytes_per_snp;
            const unsigned char *snp_ptr = raw_buf + snp_off;

            for (MKL_INT b = 0; b < full_bytes; ++b) {
                uint8_t byte = snp_ptr[b];
                if ((byte & 0xAA) == 0) continue;

                MKL_INT i  = b * 4;
                uint8_t b0 = byte & 0x03;
                uint8_t b1 = (byte >> 2) & 0x03;
                uint8_t b2 = (byte >> 4) & 0x03;
                uint8_t b3 = (byte >> 6) & 0x03;

                if (b0 & 0x02) {
                    col_ind[write_idx] = i;
                    values[write_idx]  = GENO_LUT[b0];
                    write_idx++;
                }
                if (b1 & 0x02) {
                    col_ind[write_idx] = i + 1;
                    values[write_idx]  = GENO_LUT[b1];
                    write_idx++;
                }
                if (b2 & 0x02) {
                    col_ind[write_idx] = i + 2;
                    values[write_idx]  = GENO_LUT[b2];
                    write_idx++;
                }
                if (b3 & 0x02) {
                    col_ind[write_idx] = i + 3;
                    values[write_idx]  = GENO_LUT[b3];
                    write_idx++;
                }
            }

            if (tail_base < N) {
                uint8_t last_byte = snp_ptr[full_bytes];
                for (MKL_INT i = tail_base; i < N; ++i) {
                    uint8_t bits = (last_byte >> ((i - tail_base) * 2)) & 0x03;
                    if (bits & 0x02) {
                        col_ind[write_idx] = i;
                        values[write_idx]  = GENO_LUT[bits];
                        write_idx++;
                    }
                }
            }

            row_ptr[j + 1] = write_idx;

#ifdef POSIX_MADV_DONTNEED
            if (snp_off - last_evicted >= evict_stride) {
                advise_mmap_range((char *)mapped_base + last_evicted, snp_off - last_evicted, POSIX_MADV_DONTNEED);
                last_evicted = snp_off;
            }
#endif
        }

        out_xt->rows          = M;
        out_xt->cols          = N;
        out_xt->nnz           = total_nnz;
        out_xt->row_ptr       = row_ptr;
        out_xt->col_ind       = col_ind;
        out_xt->values        = values;
        out_xt->is_mmap       = 0;
        out_xt->row_ptr_bytes = row_ptr_bytes;
        out_xt->col_ind_bytes = col_ind_bytes;
        out_xt->values_bytes  = values_bytes;
    } else {
        int fd_rp  = open_unlinked_scratch_fd("xt_rowptr");
        int fd_ci  = open_unlinked_scratch_fd("xt_colind");
        int fd_val = open_unlinked_scratch_fd("xt_values");
        if (fd_rp < 0 || fd_ci < 0 || fd_val < 0) {
            if (fd_rp  >= 0) close(fd_rp);
            if (fd_ci  >= 0) close(fd_ci);
            if (fd_val >= 0) close(fd_val);
            cpu_timer_destroy(&step_timer);
            return -4;
        }

        enum { STAGE_CAP = 8192 };
        MKL_INT rp_stage[STAGE_CAP];
        MKL_INT ci_stage[STAGE_CAP];
        double  val_stage[STAGE_CAP];
        size_t  rp_cnt  = 0;
        size_t  nnz_cnt = 0;

        MKL_INT write_idx = 0;
        rp_stage[rp_cnt++] = 0;

        int io_err = 0;
        for (MKL_INT j = 0; j < M && !io_err; ++j) {
            const size_t snp_off = (size_t)j * bytes_per_snp;
            const unsigned char *snp_ptr = raw_buf + snp_off;

            for (MKL_INT b = 0; b < full_bytes; ++b) {
                uint8_t byte = snp_ptr[b];
                if ((byte & 0xAA) == 0) continue;

                MKL_INT i = b * 4;
                uint8_t bits_arr[4] = {
                    (uint8_t)(byte & 0x03),
                    (uint8_t)((byte >> 2) & 0x03),
                    (uint8_t)((byte >> 4) & 0x03),
                    (uint8_t)((byte >> 6) & 0x03)
                };

                for (int lane = 0; lane < 4; ++lane) {
                    if (bits_arr[lane] & 0x02) {
                        ci_stage[nnz_cnt]  = i + lane;
                        val_stage[nnz_cnt] = GENO_LUT[bits_arr[lane]];
                        nnz_cnt++;
                        write_idx++;

                        if (nnz_cnt == STAGE_CAP) {
                            if (write_all_bytes(fd_ci, ci_stage, STAGE_CAP * sizeof(MKL_INT)) != 0 ||
                                write_all_bytes(fd_val, val_stage, STAGE_CAP * sizeof(double)) != 0) {
                                io_err = 1;
                                break;
                            }
                            nnz_cnt = 0;
                        }
                    }
                }
                if (io_err) break;
            }

            if (!io_err && tail_base < N) {
                uint8_t last_byte = snp_ptr[full_bytes];
                for (MKL_INT i = tail_base; i < N; ++i) {
                    uint8_t bits = (last_byte >> ((i - tail_base) * 2)) & 0x03;
                    if (bits & 0x02) {
                        ci_stage[nnz_cnt]  = i;
                        val_stage[nnz_cnt] = GENO_LUT[bits];
                        nnz_cnt++;
                        write_idx++;

                        if (nnz_cnt == STAGE_CAP) {
                            if (write_all_bytes(fd_ci, ci_stage, STAGE_CAP * sizeof(MKL_INT)) != 0 ||
                                write_all_bytes(fd_val, val_stage, STAGE_CAP * sizeof(double)) != 0) {
                                io_err = 1;
                                break;
                            }
                            nnz_cnt = 0;
                        }
                    }
                }
            }

            if (!io_err) {
                rp_stage[rp_cnt++] = write_idx;
                if (rp_cnt == STAGE_CAP) {
                    if (write_all_bytes(fd_rp, rp_stage, STAGE_CAP * sizeof(MKL_INT)) != 0) {
                        io_err = 1;
                    }
                    rp_cnt = 0;
                }
            }

#ifdef POSIX_MADV_DONTNEED
            if (snp_off - last_evicted >= evict_stride) {
                advise_mmap_range((char *)mapped_base + last_evicted, snp_off - last_evicted, POSIX_MADV_DONTNEED);
                last_evicted = snp_off;
            }
#endif
        }

        if (!io_err && total_nnz_64 == 0) {
            ci_stage[0]  = 0;
            val_stage[0] = 0.0;
            nnz_cnt      = 1;
        }

        if (!io_err && rp_cnt > 0) {
            if (write_all_bytes(fd_rp, rp_stage, rp_cnt * sizeof(MKL_INT)) != 0) io_err = 1;
        }
        if (!io_err && nnz_cnt > 0) {
            if (write_all_bytes(fd_ci, ci_stage, nnz_cnt * sizeof(MKL_INT)) != 0 ||
                write_all_bytes(fd_val, val_stage, nnz_cnt * sizeof(double)) != 0) {
                io_err = 1;
            }
        }

        if (io_err) {
            close(fd_rp);
            close(fd_ci);
            close(fd_val);
            cpu_timer_destroy(&step_timer);
            return -4;
        }

        MKL_INT *rp_map  = (MKL_INT *)mmap(NULL, row_ptr_bytes, PROT_READ, MAP_PRIVATE, fd_rp, 0);
        MKL_INT *ci_map  = (MKL_INT *)mmap(NULL, col_ind_bytes, PROT_READ, MAP_PRIVATE, fd_ci, 0);
        double  *val_map = (double *)mmap(NULL, values_bytes,  PROT_READ, MAP_PRIVATE, fd_val, 0);

        close(fd_rp);
        close(fd_ci);
        close(fd_val);

        if (rp_map == MAP_FAILED || ci_map == MAP_FAILED || val_map == MAP_FAILED) {
            if (rp_map  != MAP_FAILED) munmap(rp_map, row_ptr_bytes);
            if (ci_map  != MAP_FAILED) munmap(ci_map, col_ind_bytes);
            if (val_map != MAP_FAILED) munmap(val_map, values_bytes);
            cpu_timer_destroy(&step_timer);
            return -4;
        }

#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(rp_map,  row_ptr_bytes, POSIX_MADV_DONTNEED);
        advise_mmap_range(ci_map,  col_ind_bytes, POSIX_MADV_DONTNEED);
        advise_mmap_range(val_map, values_bytes,  POSIX_MADV_DONTNEED);
#endif

        out_xt->rows          = M;
        out_xt->cols          = N;
        out_xt->nnz           = total_nnz;
        out_xt->row_ptr       = rp_map;
        out_xt->col_ind       = ci_map;
        out_xt->values        = val_map;
        out_xt->is_mmap       = 1;
        out_xt->row_ptr_bytes = row_ptr_bytes;
        out_xt->col_ind_bytes = col_ind_bytes;
        out_xt->values_bytes  = values_bytes;
    }

    double step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "02b_load_plink_pass2_csr", step_dt);
    return 0;
}

/* ============================================================================
 * 1B. Build X (N x M) from X^T via RAM-Bounded Sample Strip-Mining
 *     (Eliminates random disk page faults when X is disk-backed)
 * ============================================================================ */

static int build_x_from_xt_stripmined(
    const CsrMatrix *Xt, const bool use_heap_x,
    const char *log_dir, CsrMatrix *out_x
) {
    memset(out_x, 0, sizeof(*out_x));

    CPUTimer step_timer;
    cpu_timer_init(&step_timer, "Build X CSR from Xt");

    const MKL_INT N            = Xt->cols;
    const MKL_INT M            = Xt->rows;
    const MKL_INT total_nnz    = Xt->nnz;
    const int64_t total_nnz_64 = (int64_t)total_nnz;

    const size_t nnz_alloc_elems = (total_nnz_64 > 0) ? (size_t)total_nnz_64 : 1;
    const size_t row_ptr_bytes   = ((size_t)N + 1) * sizeof(MKL_INT);
    const size_t col_ind_bytes   = nnz_alloc_elems * sizeof(MKL_INT);
    const size_t values_bytes    = nnz_alloc_elems * sizeof(double);

    const MKL_INT *row_ptr_T = Xt->row_ptr;
    const MKL_INT *col_ind_T = Xt->col_ind;
    const double  *values_T  = Xt->values;

    /* Fast path: X fits in heap RAM -> build directly in one pass without scratch files */
    if (use_heap_x) {
        MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N, sizeof(MKL_INT));
        MKL_INT *row_ptr    = (MKL_INT *)malloc(row_ptr_bytes);
        MKL_INT *col_ind    = (MKL_INT *)malloc(col_ind_bytes);
        double  *values     = (double *)malloc(values_bytes);
        MKL_INT *curr_pos   = (MKL_INT *)malloc((size_t)N * sizeof(MKL_INT));

        if (!row_counts || !row_ptr || !col_ind || !values || !curr_pos) {
            free(row_counts);
            free(row_ptr);
            free(col_ind);
            free(values);
            free(curr_pos);
            cpu_timer_destroy(&step_timer);
            return -4;
        }

        if (total_nnz_64 == 0) {
            col_ind[0] = 0;
            values[0]  = 0.0;
        }

        for (int64_t p = 0; p < total_nnz_64; ++p) {
            row_counts[col_ind_T[p]]++;
        }

        row_ptr[0] = 0;
        for (MKL_INT i = 0; i < N; ++i) {
            row_ptr[i + 1] = row_ptr[i] + row_counts[i];
            curr_pos[i]    = row_ptr[i];
        }
        free(row_counts);

        for (MKL_INT j = 0; j < M; ++j) {
            int64_t r_start = (int64_t)row_ptr_T[j];
            int64_t r_end   = (int64_t)row_ptr_T[j + 1];
            for (int64_t p = r_start; p < r_end; ++p) {
                MKL_INT i    = col_ind_T[p];
                MKL_INT idx  = curr_pos[i]++;
                col_ind[idx] = j;
                values[idx]  = values_T[p];
            }
        }
        free(curr_pos);

        out_x->rows          = N;
        out_x->cols          = M;
        out_x->nnz           = total_nnz;
        out_x->row_ptr       = row_ptr;
        out_x->col_ind       = col_ind;
        out_x->values        = values;
        out_x->is_mmap       = 0;
        out_x->row_ptr_bytes = row_ptr_bytes;
        out_x->col_ind_bytes = col_ind_bytes;
        out_x->values_bytes  = values_bytes;

        double step_dt = cpu_timer_destroy(&step_timer);
        time_tracker_log(0, log_dir, "02c_build_x_from_xt_csr", step_dt);
        return 0;
    }

    /* Low-RAM path: Sample strip-mining into unlinked disk-backed mmap files */
    int fd_rp  = open_unlinked_scratch_fd("x_rowptr");
    int fd_ci  = open_unlinked_scratch_fd("x_colind");
    int fd_val = open_unlinked_scratch_fd("x_values");
    if (fd_rp < 0 || fd_ci < 0 || fd_val < 0) {
        if (fd_rp  >= 0) close(fd_rp);
        if (fd_ci  >= 0) close(fd_ci);
        if (fd_val >= 0) close(fd_val);
        cpu_timer_destroy(&step_timer);
        return -4;
    }

    /* Size sample strip S_strip so strip buffers fit inside <= 25% of free RAM (max 64 MB) */
    const size_t avail_ram = get_available_ram_bytes();
    size_t strip_budget = (avail_ram > 0) ? (avail_ram / 4) : (32ULL * 1024ULL * 1024ULL);
    if (strip_budget > 64ULL * 1024ULL * 1024ULL) strip_budget = 64ULL * 1024ULL * 1024ULL;
    if (strip_budget < 2ULL * 1024ULL * 1024ULL)  strip_budget = 2ULL * 1024ULL * 1024ULL;

    double avg_nnz_per_sample = (N > 0) ? ((double)total_nnz_64 / (double)N) : 0.0;
    double est_bytes_per_sample =
        3.0 * (double)sizeof(MKL_INT) +
        1.5 * avg_nnz_per_sample * (double)(sizeof(MKL_INT) + sizeof(double));
    if (est_bytes_per_sample < 32.0) est_bytes_per_sample = 32.0;

    MKL_INT S_strip = (MKL_INT)((double)strip_budget / est_bytes_per_sample);
    if (S_strip < 64) S_strip = 64;
    if (S_strip > N)  S_strip = N;

    MKL_INT *strip_counts   = (MKL_INT *)malloc((size_t)S_strip * sizeof(MKL_INT));
    MKL_INT *strip_row_ptr  = (MKL_INT *)malloc((size_t)S_strip * sizeof(MKL_INT));
    MKL_INT *strip_curr_pos = (MKL_INT *)malloc((size_t)S_strip * sizeof(MKL_INT));

    if (!strip_counts || !strip_row_ptr || !strip_curr_pos) {
        free(strip_counts);
        free(strip_row_ptr);
        free(strip_curr_pos);
        close(fd_rp);
        close(fd_ci);
        close(fd_val);
        cpu_timer_destroy(&step_timer);
        return -4;
    }

    int64_t global_nnz_written = 0;
    int io_err = 0;

    for (MKL_INT i0 = 0; i0 < N && !io_err; i0 += S_strip) {
        MKL_INT i1     = (i0 + S_strip < N) ? (i0 + S_strip) : N;
        MKL_INT b_rows = i1 - i0;

        memset(strip_counts, 0, (size_t)b_rows * sizeof(MKL_INT));
        int64_t strip_nnz = 0;

        /* Strip Pass A: Count exact non-zeros per sample row in [i0, i1) via binary search on X^T */
        for (MKL_INT j = 0; j < M; ++j) {
            int64_t r_start = (int64_t)row_ptr_T[j];
            int64_t r_end   = (int64_t)row_ptr_T[j + 1];
            int64_t p       = lower_bound_mkl(col_ind_T, r_start, r_end, i0);
            while (p < r_end && col_ind_T[p] < i1) {
                strip_counts[col_ind_T[p] - i0]++;
                strip_nnz++;
                p++;
            }
        }

        MKL_INT local_acc = 0;
        for (MKL_INT r = 0; r < b_rows; ++r) {
            strip_curr_pos[r] = local_acc;
            strip_row_ptr[r]  = (MKL_INT)(global_nnz_written + (int64_t)local_acc);
            local_acc        += strip_counts[r];
        }

        if (strip_nnz > 0) {
            MKL_INT *strip_ci  = (MKL_INT *)malloc((size_t)strip_nnz * sizeof(MKL_INT));
            double  *strip_val = (double *)malloc((size_t)strip_nnz * sizeof(double));
            if (!strip_ci || !strip_val) {
                free(strip_ci);
                free(strip_val);
                io_err = 1;
                break;
            }

            /* Strip Pass B: Populate strip CSR in RAM (col_ind is naturally sorted by j) */
            for (MKL_INT j = 0; j < M; ++j) {
                int64_t r_start = (int64_t)row_ptr_T[j];
                int64_t r_end   = (int64_t)row_ptr_T[j + 1];
                int64_t p       = lower_bound_mkl(col_ind_T, r_start, r_end, i0);
                while (p < r_end && col_ind_T[p] < i1) {
                    MKL_INT local_i   = col_ind_T[p] - i0;
                    MKL_INT idx       = strip_curr_pos[local_i]++;
                    strip_ci[idx]     = j;
                    strip_val[idx]    = values_T[p];
                    p++;
                }
            }

            if (write_all_bytes(fd_rp,  strip_row_ptr, (size_t)b_rows * sizeof(MKL_INT)) != 0 ||
                write_all_bytes(fd_ci,  strip_ci,      (size_t)strip_nnz * sizeof(MKL_INT)) != 0 ||
                write_all_bytes(fd_val, strip_val,     (size_t)strip_nnz * sizeof(double)) != 0) {
                io_err = 1;
            }

            free(strip_ci);
            free(strip_val);
        } else {
            if (write_all_bytes(fd_rp, strip_row_ptr, (size_t)b_rows * sizeof(MKL_INT)) != 0) {
                io_err = 1;
            }
        }

        global_nnz_written += strip_nnz;

#ifdef POSIX_MADV_DONTNEED
        if (Xt->is_mmap && total_nnz_64 > 0) {
            advise_mmap_range(col_ind_T, (size_t)total_nnz_64 * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
            advise_mmap_range(values_T,  (size_t)total_nnz_64 * sizeof(double),  POSIX_MADV_DONTNEED);
        }
#endif
    }

    free(strip_counts);
    free(strip_row_ptr);
    free(strip_curr_pos);

    if (!io_err) {
        MKL_INT final_rp = (MKL_INT)global_nnz_written;
        if (write_all_bytes(fd_rp, &final_rp, sizeof(MKL_INT)) != 0) {
            io_err = 1;
        }
        if (!io_err && total_nnz_64 == 0) {
            MKL_INT zero_ci  = 0;
            double  zero_val = 0.0;
            if (write_all_bytes(fd_ci,  &zero_ci,  sizeof(MKL_INT)) != 0 ||
                write_all_bytes(fd_val, &zero_val, sizeof(double)) != 0) {
                io_err = 1;
            }
        }
    }

    if (io_err) {
        close(fd_rp);
        close(fd_ci);
        close(fd_val);
        cpu_timer_destroy(&step_timer);
        return -4;
    }

    MKL_INT *rp_map  = (MKL_INT *)mmap(NULL, row_ptr_bytes, PROT_READ, MAP_PRIVATE, fd_rp, 0);
    MKL_INT *ci_map  = (MKL_INT *)mmap(NULL, col_ind_bytes, PROT_READ, MAP_PRIVATE, fd_ci, 0);
    double  *val_map = (double *)mmap(NULL, values_bytes,  PROT_READ, MAP_PRIVATE, fd_val, 0);

    close(fd_rp);
    close(fd_ci);
    close(fd_val);

    if (rp_map == MAP_FAILED || ci_map == MAP_FAILED || val_map == MAP_FAILED) {
        if (rp_map  != MAP_FAILED) munmap(rp_map, row_ptr_bytes);
        if (ci_map  != MAP_FAILED) munmap(ci_map, col_ind_bytes);
        if (val_map != MAP_FAILED) munmap(val_map, values_bytes);
        cpu_timer_destroy(&step_timer);
        return -4;
    }

#ifdef POSIX_MADV_DONTNEED
    advise_mmap_range(rp_map,  row_ptr_bytes, POSIX_MADV_DONTNEED);
    advise_mmap_range(ci_map,  col_ind_bytes, POSIX_MADV_DONTNEED);
    advise_mmap_range(val_map, values_bytes,  POSIX_MADV_DONTNEED);
#endif

    out_x->rows          = N;
    out_x->cols          = M;
    out_x->nnz           = total_nnz;
    out_x->row_ptr       = rp_map;
    out_x->col_ind       = ci_map;
    out_x->values        = val_map;
    out_x->is_mmap       = 1;
    out_x->row_ptr_bytes = row_ptr_bytes;
    out_x->col_ind_bytes = col_ind_bytes;
    out_x->values_bytes  = values_bytes;

    double step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "02c_build_x_from_xt_csr", step_dt);
    return 0;
}

/* ============================================================================
 * 1C. Top-Level PLINK Loader Producing Dual CSR (X and X^T)
 * ============================================================================ */

static int load_plink_dual_csr(
    const char *prefix, const char *log_dir,
    const int d, double *load_time,
    CsrMatrix *out_x, CsrMatrix *out_xt
) {
    memset(out_x,  0, sizeof(*out_x));
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time dual_csr");

    char path_buf[512];

    /* --- STEP 1: Parse global N (samples) and M (SNPs) --- */
    cpu_timer_init(&step_timer, "Load Meta Dims");
    snprintf(path_buf, sizeof(path_buf), "%s/data.fam", prefix);
    MKL_INT N = count_file_lines(path_buf);

    snprintf(path_buf, sizeof(path_buf), "%s/data.bim", prefix);
    MKL_INT M = count_file_lines(path_buf);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "01a_meta_parse_dims", step_dt);

    if (N <= 0 || M <= 0) {
        cpu_timer_destroy(&timer);
        return -1;
    }

    const size_t bytes_per_snp = ((size_t)N + 3) / 4;
    const size_t total_bytes   = (size_t)M * bytes_per_snp;
    const off_t  file_req_size = 3 + (off_t)total_bytes;

    /* --- STEP 2: Open .bed, validate header & size, map read-only --- */
    snprintf(path_buf, sizeof(path_buf), "%s/data.bed", prefix);
    int fd = open(path_buf, O_RDONLY);
    if (fd < 0) {
        cpu_timer_destroy(&timer);
        return -2;
    }

    unsigned char header[3];
    if (pread(fd, header, 3, 0) != 3 ||
        header[0] != 0x6C || header[1] != 0x1B || header[2] != 0x01) {
        close(fd);
        cpu_timer_destroy(&timer);
        return -3;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < file_req_size) {
        close(fd);
        cpu_timer_destroy(&timer);
        return -5;
    }

    const size_t map_len = (size_t)file_req_size;
    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        cpu_timer_destroy(&timer);
        return -4;
    }

#ifdef POSIX_MADV_SEQUENTIAL
    posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    const unsigned char *raw_buf = (const unsigned char *)mapped + 3;

    /* --- STEP 3: Pass 1 — Scalar NNZ popcount (zero auxiliary arrays) --- */
    cpu_timer_init(&step_timer, "Load Pass 1 Scalar NNZ");

    uint8_t byte_nnz_lut[256];
    for (int b = 0; b < 256; ++b) {
        byte_nnz_lut[b] = (uint8_t)(
            ((b >> 1) & 0x01) +
            ((b >> 3) & 0x01) +
            ((b >> 5) & 0x01) +
            ((b >> 7) & 0x01)
        );
    }

    const MKL_INT full_bytes   = N / 4;
    const MKL_INT tail_base    = full_bytes * 4;
    const size_t  evict_stride = 64ULL * 1024ULL * 1024ULL;
    size_t        last_evicted = 0;
    int64_t       total_nnz_64 = 0;

    for (MKL_INT j = 0; j < M; ++j) {
        const size_t snp_off = (size_t)j * bytes_per_snp;
        const unsigned char *snp_ptr = raw_buf + snp_off;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            total_nnz_64 += byte_nnz_lut[snp_ptr[b]];
        }

        if (tail_base < N) {
            uint8_t last_byte = snp_ptr[full_bytes];
            for (MKL_INT i = tail_base; i < N; ++i) {
                total_nnz_64 += (last_byte >> ((i - tail_base) * 2 + 1)) & 0x01;
            }
        }

#ifdef POSIX_MADV_DONTNEED
        if (snp_off - last_evicted >= evict_stride) {
            advise_mmap_range((char *)mapped + last_evicted, snp_off - last_evicted, POSIX_MADV_DONTNEED);
            last_evicted = snp_off;
        }
#endif
    }

#ifdef POSIX_MADV_DONTNEED
    if (map_len > last_evicted) {
        advise_mmap_range((char *)mapped + last_evicted, map_len - last_evicted, POSIX_MADV_DONTNEED);
    }
#endif

    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "02a_load_plink_pass1_nnz", step_dt);

    /* --- STEP 4: Decide heap vs disk-backed mmap independently for X^T and X --- */
    const size_t nnz_alloc_elems  = (total_nnz_64 > 0) ? (size_t)total_nnz_64 : 1;
    const size_t nnz_payload_bytes = nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double));
    const size_t csr_xt_bytes     = ((size_t)M + 1) * sizeof(MKL_INT) + nnz_payload_bytes;
    const size_t csr_x_bytes      = ((size_t)N + 1) * sizeof(MKL_INT) + nnz_payload_bytes;

    const size_t d_sz = (d > 0) ? (size_t)d : 1;
    const size_t power_work_bytes =
        ((size_t)N * d_sz + (size_t)M * d_sz + d_sz * d_sz) * sizeof(double);

    const size_t avail_ram = get_available_ram_bytes();
    const bool use_heap_xt = (avail_ram == 0) ||
        ((csr_xt_bytes + power_work_bytes) <= (size_t)((double)avail_ram * 0.45));
    const bool use_heap_x  = (avail_ram == 0) ||
        (((use_heap_xt ? csr_xt_bytes : 0) + csr_x_bytes + power_work_bytes) <=
         (size_t)((double)avail_ram * 0.55));

    int err = build_xt_from_bed(
        raw_buf, mapped, map_len, N, M, total_nnz_64,
        use_heap_xt, log_dir, out_xt
    );

    mem_tracker_log(0, log_dir, "02_load_plink_before_munmap");
    munmap(mapped, map_len);

    if (err != 0) {
        csr_free(out_xt);
        cpu_timer_destroy(&timer);
        return err;
    }

    /* --- STEP 5: Build X (N x M) from X^T (heap or sample strip-mined mmap) --- */
    err = build_x_from_xt_stripmined(out_xt, use_heap_x, log_dir, out_x);
    if (err != 0) {
        csr_free(out_x);
        csr_free(out_xt);
        cpu_timer_destroy(&timer);
        return err;
    }

    *load_time = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "02_load_plink_total", *load_time);
    return 0;
}

/* ============================================================================
 * 2. All-NON_TRANSPOSE Tiled Block Power Iteration using Dual CSR (X & X^T)
 * ============================================================================ */

static void orthonormalize_v(const MKL_INT M, const int d, double *V, double *Vt_R) {
    if (M <= 0 || d <= 0) return;

    cblas_dgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        d, d, M,
        1.0, V, d,
        V, d,
        0.0, Vt_R, d
    );

    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    if (info != 0) {
        for (int k = 0; k < d; ++k) {
            Vt_R[(size_t)k * d + k] += 1e-12;
        }
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    }

    cblas_dtrsm(
        CblasRowMajor, CblasRight, CblasUpper,
        CblasNoTrans, CblasNonUnit,
        M, d,
        1.0, Vt_R, d,
        V, d
    );
}

static MKL_INT compute_safe_row_tile(
    const MKL_INT num_rows, const size_t csr_bytes, const size_t avail_ram
) {
    if (num_rows <= 0) return 1;
    size_t tile_budget = (avail_ram > 0) ? (avail_ram / 8) : (64ULL * 1024ULL * 1024ULL);
    if (tile_budget > 64ULL * 1024ULL * 1024ULL) tile_budget = 64ULL * 1024ULL * 1024ULL;
    if (tile_budget < 1024ULL * 1024ULL)         tile_budget = 1024ULL * 1024ULL;

    double avg_bytes_per_row = (double)csr_bytes / (double)num_rows;
    if (avg_bytes_per_row < 1.0) avg_bytes_per_row = 1.0;

    MKL_INT est_tile = (MKL_INT)((double)tile_budget / avg_bytes_per_row);
    if (est_tile < 1024) est_tile = 1024;
    return (num_rows < est_tile) ? num_rows : est_tile;
}

static void block_power_iter_dual_csr(
    const MKL_INT N, const MKL_INT M, const int d,
    const int n_iter, const CsrMatrix *X, const CsrMatrix *Xt,
    const char *log_dir, double *U,
    unsigned int random_state
) {
    if (N <= 0 || d <= 0) return;

    const size_t nd_elems = (size_t)N * (size_t)d;
    if (M <= 0 || !X || !X->row_ptr || !Xt || !Xt->row_ptr) {
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    const MKL_INT *row_ptr_X = X->row_ptr;
    const MKL_INT *col_ind_X = X->col_ind;
    const double  *values_X  = X->values;

    const MKL_INT *row_ptr_T = Xt->row_ptr;
    const MKL_INT *col_ind_T = Xt->col_ind;
    const double  *values_T  = Xt->values;

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init V");

    const int64_t total_nnz = (int64_t)row_ptr_X[N] - (int64_t)row_ptr_X[0];
    if (total_nnz <= 0) {
        cpu_timer_destroy(&timer);
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    const size_t csr_x_bytes  = ((size_t)N + 1) * sizeof(MKL_INT) +
                                (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));
    const size_t csr_xt_bytes = ((size_t)M + 1) * sizeof(MKL_INT) +
                                (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));

    const size_t avail_ram = get_available_ram_bytes();
    const bool ooc_X  = X->is_mmap  || ((avail_ram > 0) && (csr_x_bytes  > avail_ram / 2));
    const bool ooc_Xt = Xt->is_mmap || ((avail_ram > 0) && (csr_xt_bytes > avail_ram / 2));

    const MKL_INT row_tile_X  = ooc_X  ? compute_safe_row_tile(N, csr_x_bytes,  avail_ram) : N;
    const MKL_INT row_tile_Xt = ooc_Xt ? compute_safe_row_tile(M, csr_xt_bytes, avail_ram) : M;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    /* Create & optimize persistent NON_TRANSPOSE MKL handles for in-RAM matrices */
    sparse_matrix_t X_handle  = NULL;
    sparse_matrix_t Xt_handle = NULL;

    if (!ooc_X) {
        mkl_sparse_d_create_csr(
            &X_handle, SPARSE_INDEX_BASE_ZERO,
            N, M,
            (MKL_INT *)row_ptr_X,
            (MKL_INT *)(row_ptr_X + 1),
            (MKL_INT *)col_ind_X,
            (double *)values_X
        );
        mkl_sparse_set_mm_hint(
            X_handle, SPARSE_OPERATION_NON_TRANSPOSE, descr,
            SPARSE_LAYOUT_ROW_MAJOR, d, n_iter + 1
        );
        mkl_sparse_optimize(X_handle);
    }

    if (!ooc_Xt) {
        mkl_sparse_d_create_csr(
            &Xt_handle, SPARSE_INDEX_BASE_ZERO,
            M, N,
            (MKL_INT *)row_ptr_T,
            (MKL_INT *)(row_ptr_T + 1),
            (MKL_INT *)col_ind_T,
            (double *)values_T
        );
        mkl_sparse_set_mm_hint(
            Xt_handle, SPARSE_OPERATION_NON_TRANSPOSE, descr,
            SPARSE_LAYOUT_ROW_MAJOR, d, (n_iter > 0) ? n_iter : 1
        );
        mkl_sparse_optimize(Xt_handle);
    }

    const size_t v_elems       = (size_t)M * (size_t)d;
    const size_t v_total_bytes = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram = get_available_ram_bytes();
    if (cur_avail_ram > 0 && v_total_bytes > cur_avail_ram) {
        fprintf(stderr, "V + Vt_R (%zu bytes) exceeds available RAM (%zu bytes)\n",
                v_total_bytes, cur_avail_ram);
        if (X_handle)  mkl_sparse_destroy(X_handle);
        if (Xt_handle) mkl_sparse_destroy(Xt_handle);
        exit(1);
    }

    double *V    = (double *)aligned_alloc_64(v_elems * sizeof(double));
    double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if (!V || !Vt_R) {
        fprintf(stderr, "Failed to allocate V (%zu bytes)\n", v_elems * sizeof(double));
        if (X_handle)  mkl_sparse_destroy(X_handle);
        if (Xt_handle) mkl_sparse_destroy(Xt_handle);
        if (V)    mkl_free(V);
        if (Vt_R) mkl_free(Vt_R);
        exit(1);
    }

    VSLStreamStatePtr stream;
    vslNewStream(&stream, VSL_BRNG_MT19937, random_state);
    const size_t max_vsl_chunk = 1ULL << 29;
    for (size_t offset = 0; offset < v_elems; offset += max_vsl_chunk) {
        MKL_INT count = (MKL_INT)((v_elems - offset < max_vsl_chunk) ? (v_elems - offset) : max_vsl_chunk);
        vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, V + offset, 0.0, 1.0);
    }
    vslDeleteStream(&stream);

    orthonormalize_v(M, d, V, Vt_R);

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(0, log_dir, "03b_power_init_V");
    time_tracker_log(0, log_dir, "03b_power_init_V", dt);

    /* Power Iteration Loop — 100% SPARSE_OPERATION_NON_TRANSPOSE, beta = 0.0 */
    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "Power Iteration");

        /* Step 1: Forward pass U = X * V (NON_TRANSPOSE on N x M matrix X) */
        cpu_timer_init(&timer, "Step 1: Forward SpMM (X * V)");
        if (!ooc_X) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
        } else {
            for (MKL_INT r0 = 0; r0 < N; r0 += row_tile_X) {
                MKL_INT r1     = (r0 + row_tile_X < N) ? (r0 + row_tile_X) : N;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < N) {
                    MKL_INT r2         = (r1 + row_tile_X < N) ? (r1 + row_tile_X) : N;
                    int64_t next_start = (int64_t)row_ptr_X[r1];
                    int64_t next_nnz   = (int64_t)row_ptr_X[r2] - next_start;
                    if (next_nnz > 0) {
                        advise_mmap_range(col_ind_X + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values_X + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                sparse_matrix_t tile_X;
                mkl_sparse_d_create_csr(
                    &tile_X, SPARSE_INDEX_BASE_ZERO,
                    b_rows, M,
                    (MKL_INT *)(row_ptr_X + r0),
                    (MKL_INT *)(row_ptr_X + r0 + 1),
                    (MKL_INT *)col_ind_X,
                    (double *)values_X
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_X, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V, d, d,
                    0.0, U + (size_t)r0 * (size_t)d, d
                );
                mkl_sparse_destroy(tile_X);

#ifdef POSIX_MADV_DONTNEED
                int64_t cur_start = (int64_t)row_ptr_X[r0];
                int64_t cur_nnz   = (int64_t)row_ptr_X[r1] - cur_start;
                if (cur_nnz > 0) {
                    advise_mmap_range(col_ind_X + cur_start, (size_t)cur_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                    advise_mmap_range(values_X + cur_start,  (size_t)cur_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
                }
#endif
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(0, log_dir, "04a_power_forward_spmm", iter, dt);

        /* Step 2: Backward pass V = X^T * U (NON_TRANSPOSE on M x N matrix Xt) */
        cpu_timer_init(&timer, "Step 2: Backward SpMM (Xt * U)");
        if (!ooc_Xt) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Xt_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, U, d, d, 0.0, V, d);
        } else {
            for (MKL_INT c0 = 0; c0 < M; c0 += row_tile_Xt) {
                MKL_INT c1     = (c0 + row_tile_Xt < M) ? (c0 + row_tile_Xt) : M;
                MKL_INT b_snps = c1 - c0;

#ifdef POSIX_MADV_WILLNEED
                if (c1 < M) {
                    MKL_INT c2         = (c1 + row_tile_Xt < M) ? (c1 + row_tile_Xt) : M;
                    int64_t next_start = (int64_t)row_ptr_T[c1];
                    int64_t next_nnz   = (int64_t)row_ptr_T[c2] - next_start;
                    if (next_nnz > 0) {
                        advise_mmap_range(col_ind_T + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values_T + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                sparse_matrix_t tile_Xt;
                mkl_sparse_d_create_csr(
                    &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                    b_snps, N,
                    (MKL_INT *)(row_ptr_T + c0),
                    (MKL_INT *)(row_ptr_T + c0 + 1),
                    (MKL_INT *)col_ind_T,
                    (double *)values_T
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, U, d, d,
                    0.0, V + (size_t)c0 * (size_t)d, d
                );
                mkl_sparse_destroy(tile_Xt);

#ifdef POSIX_MADV_DONTNEED
                int64_t cur_start = (int64_t)row_ptr_T[c0];
                int64_t cur_nnz   = (int64_t)row_ptr_T[c1] - cur_start;
                if (cur_nnz > 0) {
                    advise_mmap_range(col_ind_T + cur_start, (size_t)cur_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                    advise_mmap_range(values_T + cur_start,  (size_t)cur_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
                }
#endif
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(0, log_dir, "04c_power_backward_spmm", iter, dt);

        /* Step 3 & 4: Orthonormalize V in-place via Cholesky QR */
        cpu_timer_init(&timer, "Step 3 & 4: Cholesky QR");
        orthonormalize_v(M, d, V, Vt_R);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(0, log_dir, "04e_power_cholesky_qr", iter, dt);

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(0, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(0, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    /* Step 5: Final subspace projection U = X * V (NON_TRANSPOSE) */
    cpu_timer_init(&timer, "Step 5: Local Rayleigh-Ritz SpMM");
    if (!ooc_X) {
        mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
    } else {
        for (MKL_INT r0 = 0; r0 < N; r0 += row_tile_X) {
            MKL_INT r1     = (r0 + row_tile_X < N) ? (r0 + row_tile_X) : N;
            MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
            if (r1 < N) {
                MKL_INT r2         = (r1 + row_tile_X < N) ? (r1 + row_tile_X) : N;
                int64_t next_start = (int64_t)row_ptr_X[r1];
                int64_t next_nnz   = (int64_t)row_ptr_X[r2] - next_start;
                if (next_nnz > 0) {
                    advise_mmap_range(col_ind_X + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                    advise_mmap_range(values_X + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                }
            }
#endif
            sparse_matrix_t tile_X;
            mkl_sparse_d_create_csr(
                &tile_X, SPARSE_INDEX_BASE_ZERO,
                b_rows, M,
                (MKL_INT *)(row_ptr_X + r0),
                (MKL_INT *)(row_ptr_X + r0 + 1),
                (MKL_INT *)col_ind_X,
                (double *)values_X
            );
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_X, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V, d, d,
                0.0, U + (size_t)r0 * (size_t)d, d
            );
            mkl_sparse_destroy(tile_X);

#ifdef POSIX_MADV_DONTNEED
            int64_t cur_start = (int64_t)row_ptr_X[r0];
            int64_t cur_nnz   = (int64_t)row_ptr_X[r1] - cur_start;
            if (cur_nnz > 0) {
                advise_mmap_range(col_ind_X + cur_start, (size_t)cur_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                advise_mmap_range(values_X + cur_start,  (size_t)cur_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
            }
#endif
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "04f_power_rayleigh_ritz_spmm", dt);

    if (X_handle)  mkl_sparse_destroy(X_handle);
    if (Xt_handle) mkl_sparse_destroy(Xt_handle);

#ifdef POSIX_MADV_DONTNEED
    if (X->is_mmap) {
        advise_mmap_range(row_ptr_X, ((size_t)N + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(col_ind_X, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(values_X,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
    }
    if (Xt->is_mmap) {
        advise_mmap_range(row_ptr_T, ((size_t)M + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(col_ind_T, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(values_T,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
    }
#endif

    mem_tracker_log(0, log_dir, "04b_power_before_free");
    mkl_free(V);
    mkl_free(Vt_R);
}

/* ============================================================================
 * 3. Native int32_t K-Nearest Neighbors Extraction & Direct Binary Save
 * ============================================================================ */

static void knn_extract_i32(
    const MKL_INT N, const int d, const MKL_INT num_K_nbs,
    const char *log_dir, const double *U, int32_t *K_nbs
) {
    if (N <= 0 || num_K_nbs <= 0) return;

    const MKL_INT actual_k = (num_K_nbs < N) ? num_K_nbs : N;
    CPUTimer timer;
    double   dt = 0.0;

    if (K_nbs) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(K_nbs, (size_t)N * (size_t)num_K_nbs * sizeof(int32_t), POSIX_MADV_SEQUENTIAL);
#endif
    }

    cpu_timer_init(&timer, "kNN Squared Norms");
    const size_t norm_bytes = (size_t)N * sizeof(double);
    const size_t avail_ram  = get_available_ram_bytes();
    if (avail_ram > 0 && norm_bytes > avail_ram) {
        fprintf(stderr, "kNN sq_norms (%zu bytes) exceeds available RAM (%zu bytes)\n",
                norm_bytes, avail_ram);
        exit(1);
    }

    double *sq_norms = (double *)aligned_alloc_64(norm_bytes);
    if (!sq_norms) {
        fprintf(stderr, "Failed to allocate kNN sq_norms (%zu bytes)\n", norm_bytes);
        exit(1);
    }

    #pragma omp parallel for schedule(static)
    for (MKL_INT i = 0; i < N; ++i) {
        double norm_sq = 0.0;
        const double *u_row = U + (size_t)i * (size_t)d;
        for (int k = 0; k < d; ++k) {
            double val = u_row[k];
            norm_sq += val * val;
        }
        sq_norms[i] = norm_sq;
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "05a_knn_norms", dt);

    cpu_timer_init(&timer, "kNN Buffer Alloc");
    const size_t cur_avail_ram = get_available_ram_bytes();
    const size_t budget        = cur_avail_ram / 4;
    const size_t row_bytes     = (size_t)N * sizeof(double);
    MKL_INT max_tile           = (MKL_INT)(budget / (row_bytes > 0 ? row_bytes : 1));
    if (max_tile < 1)   max_tile = 1;
    if (max_tile > 256) max_tile = 256;

    const MKL_INT TILE_SIZE  = (N < max_tile) ? N : max_tile;
    const size_t  dist_bytes = (size_t)TILE_SIZE * (size_t)N * sizeof(double);
    if (cur_avail_ram > 0 && dist_bytes > cur_avail_ram) {
        fprintf(stderr, "kNN Dist_block (%zu bytes) exceeds available RAM (%zu bytes)\n",
                dist_bytes, cur_avail_ram);
        mkl_free(sq_norms);
        exit(1);
    }

    double *Dist_block = (double *)aligned_alloc_64(dist_bytes);
    if (!Dist_block) {
        fprintf(stderr, "Failed to allocate kNN Dist_block (%zu bytes)\n", dist_bytes);
        mkl_free(sq_norms);
        exit(1);
    }
    dt = cpu_timer_destroy(&timer);

    mem_tracker_log(0, log_dir, "05_knn_buffers_allocated");
    time_tracker_log(0, log_dir, "05b_knn_buffer_alloc", dt);

    double dgemm_sec        = 0.0;
    double heap_extract_sec = 0.0;

    for (MKL_INT block_start = 0; block_start < N; block_start += TILE_SIZE) {
        MKL_INT B_curr = (TILE_SIZE < N - block_start) ? TILE_SIZE : (N - block_start);
        const double *U_block = U + (size_t)block_start * (size_t)d;

        cpu_timer_init(&timer, "kNN dgemm");
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    B_curr, N, d,
                    1.0, U_block, d,
                    U, d,
                    0.0, Dist_block, N);
        dgemm_sec += cpu_timer_destroy(&timer);

        cpu_timer_init(&timer, "kNN Heap Search & Extract");
        #pragma omp parallel
        {
            DistPair *heap = (DistPair *)malloc((size_t)actual_k * sizeof(DistPair));
            if (!heap) {
                fprintf(stderr, "Failed to allocate thread-local kNN heap (%zu bytes)\n",
                        (size_t)actual_k * sizeof(DistPair));
                exit(1);
            }

            #pragma omp for schedule(dynamic)
            for (MKL_INT r = 0; r < B_curr; ++r) {
                MKL_INT i = block_start + r;
                const double *G_row = Dist_block + (size_t)r * (size_t)N;
                double sq_norm_i = sq_norms[i];
                int32_t *out_row = K_nbs + (size_t)i * (size_t)num_K_nbs;

                MKL_INT heap_size = 0;

                for (MKL_INT j = 0; j < N; ++j) {
                    double d_sq = (j == i) ? 0.0 : (sq_norm_i + sq_norms[j] - 2.0 * G_row[j]);
                    if (d_sq < 0.0) d_sq = 0.0;

                    if (heap_size < actual_k) {
                        heap[heap_size].dist_sq = d_sq;
                        heap[heap_size].index   = j;
                        heapify_up(heap, heap_size);
                        heap_size++;
                    } else if (d_sq < heap[0].dist_sq) {
                        heap[0].dist_sq = d_sq;
                        heap[0].index   = j;
                        heapify_down(heap, actual_k, 0);
                    }
                }

                MKL_INT current_heap_size = actual_k;
                for (MKL_INT k = actual_k - 1; k >= 0; --k) {
                    out_row[k] = (int32_t)heap[0].index;
                    heap[0]    = heap[current_heap_size - 1];
                    current_heap_size--;
                    if (current_heap_size > 0) {
                        heapify_down(heap, current_heap_size, 0);
                    }
                }

                for (MKL_INT k = actual_k; k < num_K_nbs; ++k) {
                    out_row[k] = -1;
                }
            }

            free(heap);
        }

        if (K_nbs) {
#ifdef POSIX_MADV_DONTNEED
            advise_mmap_range(
                K_nbs + (size_t)block_start * (size_t)num_K_nbs,
                (size_t)B_curr * (size_t)num_K_nbs * sizeof(int32_t),
                POSIX_MADV_DONTNEED
            );
#endif
        }
        heap_extract_sec += cpu_timer_destroy(&timer);
    }

    time_tracker_log(0, log_dir, "05d_knn_dgemm_comp", dgemm_sec);
    time_tracker_log(0, log_dir, "05e_knn_heap_update_extract", heap_extract_sec);

    mem_tracker_log(0, log_dir, "06_knn_before_free");

    mkl_free(Dist_block);
    mkl_free(sq_norms);
}

static int save_dist_mat_bin_i32(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const int32_t *K_nb,
    double *save_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Save KNN indices");

    const size_t header_size = 5 * sizeof(int32_t);

    cpu_timer_init(&step_timer, "Save Header");
    int fd = open(file_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        perror("Failed to create binary output file");
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return 1;
    }

    int32_t  N_32         = (int32_t)N;
    uint32_t seed_32      = (uint32_t)seed;
    int32_t  d_32         = (int32_t)d;
    int32_t  n_iter_32    = (int32_t)n_iter;
    int32_t  num_K_nbs_32 = (int32_t)num_K_nbs;

    char header_buf[20];
    char *ptr = header_buf;
    memcpy(ptr, &N_32,         sizeof(int32_t));  ptr += sizeof(int32_t);
    memcpy(ptr, &seed_32,      sizeof(uint32_t)); ptr += sizeof(uint32_t);
    memcpy(ptr, &d_32,         sizeof(int32_t));  ptr += sizeof(int32_t);
    memcpy(ptr, &n_iter_32,    sizeof(int32_t));  ptr += sizeof(int32_t);
    memcpy(ptr, &num_K_nbs_32, sizeof(int32_t));

    if (write_all_bytes(fd, header_buf, header_size) != 0) {
        perror("Error writing header");
        close(fd);
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return 1;
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "08a_save_header", step_dt);

    cpu_timer_init(&step_timer, "Save Direct Write");
    const size_t total_elements = (N > 0 && num_K_nbs > 0) ? ((size_t)N * (size_t)num_K_nbs) : 0;
    if (total_elements > 0) {
        const size_t total_bytes = total_elements * sizeof(int32_t);
        if (write_all_bytes(fd, K_nb, total_bytes) != 0) {
            perror("Error writing payload");
            close(fd);
            cpu_timer_destroy(&step_timer);
            cpu_timer_destroy(&timer);
            return 1;
        }
        mem_tracker_log(0, log_dir, "08_save_bin_direct_int32");
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "08b_save_convert_write", step_dt);

    close(fd);

    printf("Successfully saved K-nearest neighbor indices (int32_t) to %s\n", file_path);
    *save_time = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "08_save_bin_total", *save_time);

    return 0;
}

/* ============================================================================
 * 4. Main Entrypoint: run_naive_seq
 * ============================================================================ */

int run_naive_seq_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
) {
    if (world_size > 1) {
        printf("This only works for np=1, but found rank=%d and np=%d\n", rank, world_size);
        exit(1);
    }

    CPUTimer timer, stage_timer;
    double   stage_dt = 0.0;

    mem_tracker_log(rank, log_dir, "01_start");
    time_tracker_init(rank, log_dir);

    /* 1. Build both X (N x M) and X^T (M x N) with heap or disk-backed mmap */
    CsrMatrix X, Xt;
    int err_data = load_plink_dual_csr(read_prefix, log_dir, d, load_data_time, &X, &Xt);
    mem_tracker_log(rank, log_dir, "03_after_load_plink");

    if (err_data) {
        csr_free(&X);
        csr_free(&Xt);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return err_data;
    }

    const MKL_INT N   = X.rows;
    const MKL_INT M   = X.cols;
    const MKL_INT nnz = X.nnz;

    if (N > (MKL_INT)INT32_MAX) {
        fprintf(stderr, "Sample count N=%lld exceeds int32_t limit\n", (long long)N);
        csr_free(&X);
        csr_free(&Xt);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return -4;
    }

    /* 2. Allocate U (N x d); defer K_nb until after V, Vt_R, X, and Xt are freed */
    cpu_timer_init(&stage_timer, "Alloc U");
    const size_t u_bytes = (N > 0 && d > 0) ? ((size_t)N * (size_t)d * sizeof(double)) : 0;
    if (u_bytes > 0) {
        const size_t avail_ram = get_available_ram_bytes();
        if (avail_ram > 0 && u_bytes > avail_ram) {
            fprintf(stderr, "U (%zu bytes) exceeds available RAM (%zu bytes)\n",
                    u_bytes, avail_ram);
            csr_free(&X);
            csr_free(&Xt);
            cpu_timer_destroy(&stage_timer);
            mem_tracker_finish(rank, log_dir, world_size);
            time_tracker_finish(rank, log_dir, world_size);
            exit(1);
        }
    }

    double *U = (u_bytes > 0) ? (double *)aligned_alloc_64(u_bytes) : NULL;
    if (u_bytes > 0 && !U) {
        fprintf(stderr, "Failed to allocate U (%zu bytes)\n", u_bytes);
        csr_free(&X);
        csr_free(&Xt);
        cpu_timer_destroy(&stage_timer);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        exit(1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);
    mem_tracker_log(rank, log_dir, "03a_calc_U_alloc");
    time_tracker_log(rank, log_dir, "03a_calc_U_alloc", stage_dt);

    /* 3. Execute All-NON_TRANSPOSE Tiled Block Power Iteration on X and X^T */
    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_dual_csr(N, M, d, n_iter, &X, &Xt, log_dir, U, seed);
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04_block_power_total", *block_power_time);

    /* Release both CSR matrices before kNN allocates distance tiles */
    csr_free(&X);
    csr_free(&Xt);

    /* 4. Allocate compact int32_t K_nb (N x num_K_nbs) and compute kNN */
    cpu_timer_init(&stage_timer, "Alloc K_nb (int32)");
    const size_t k_nb_bytes = (N > 0 && num_K_nbs > 0)
        ? ((size_t)N * (size_t)num_K_nbs * sizeof(int32_t))
        : 0;
    if (k_nb_bytes > 0) {
        const size_t avail_ram = get_available_ram_bytes();
        if (avail_ram > 0 && k_nb_bytes > avail_ram) {
            fprintf(stderr, "K_nb (%zu bytes) exceeds available RAM (%zu bytes)\n",
                    k_nb_bytes, avail_ram);
            if (U) mkl_free(U);
            cpu_timer_destroy(&stage_timer);
            mem_tracker_finish(rank, log_dir, world_size);
            time_tracker_finish(rank, log_dir, world_size);
            exit(1);
        }
    }

    int32_t *K_nb = (k_nb_bytes > 0) ? (int32_t *)aligned_alloc_64(k_nb_bytes) : NULL;
    if (k_nb_bytes > 0 && !K_nb) {
        fprintf(stderr, "Failed to allocate K_nb (%zu bytes)\n", k_nb_bytes);
        if (U) mkl_free(U);
        cpu_timer_destroy(&stage_timer);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        exit(1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);
    mem_tracker_log(rank, log_dir, "03a_alloc_K_nb");
    time_tracker_log(rank, log_dir, "03a_alloc_K_nb", stage_dt);

    cpu_timer_init(&timer, "KNN");
    knn_extract_i32(N, d, num_K_nbs, log_dir, U, K_nb);
    *knn_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05_knn_total", *knn_time);

    if (K_nb && N > 0 && num_K_nbs > 0) {
        MKL_INT max_r = (N < 5) ? N : 5;
        MKL_INT max_c = (num_K_nbs < 5) ? num_K_nbs : 5;
        printf("Top %lldx%lld Submatrix of K neighbor indices:\n", (long long)max_r, (long long)max_c);
        for (MKL_INT i = 0; i < max_r; ++i) {
            printf("Row %lld: [", (long long)i);
            for (MKL_INT j = 0; j < max_c; ++j) {
                printf("%d%s", K_nb[(size_t)i * (size_t)num_K_nbs + j], (j == max_c - 1) ? "" : ", ");
            }
            printf("]\n");
        }
    }

    if (U) mkl_free(U);
    mem_tracker_log(rank, log_dir, "07_after_calculate_naive_seq");

    /* 5. Write binary results directly from int32_t buffer */
    int save_err = save_dist_mat_bin_i32(
        save_path, log_dir, N, seed, d,
        n_iter, num_K_nbs, K_nb, save_time
    );

    if (K_nb) mkl_free(K_nb);

    *N_glob_out = N;
    *M_glob_out = M;
    *nnz_out    = nnz;

    mem_tracker_finish(rank, log_dir, world_size);
    time_tracker_finish(rank, log_dir, world_size);
    return save_err;
}
