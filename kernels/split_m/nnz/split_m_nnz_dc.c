#define _XOPEN_SOURCE 700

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
#include <sys/types.h>
#include <unistd.h>

#include "../../kernels.h"
#include "../utils.h"

#define NNZ_SAMPLE_TARGET 4096

/* ============================================================================
 * Internal Data Structures & Low-RAM Scratch Helpers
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
} LocalCsrMatrix;

/* Prototypes implemented in utils_2.c */
void calculate_dual_csr_split_m(
    const MKL_INT N, const MKL_INT M_local,
    const MKL_INT M_global, const int rank,
    const int world_size, const int d, const int n_iter,
    const MKL_INT num_K_nbs,
    const MKL_INT *row_ptr_X, const MKL_INT *col_ind_X, const double *values_X, const int x_is_mmap,
    const MKL_INT *row_ptr_Xt, const MKL_INT *col_ind_Xt, const double *values_Xt, const int xt_is_mmap,
    const char *log_dir, int32_t *K_nb,
    double *block_power_time, double *knn_time,
    const unsigned int seed
);

int save_dist_mat_bin_i32_split_m(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const int32_t *K_nb,
    const int rank, const int world_size,
    double *save_time
);

static void local_csr_free(LocalCsrMatrix *mat) {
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

static int open_unlinked_scratch_fd(const int rank, const char *tag) {
    char tmpl[512];
    const char *scratch = get_scratch_dir();
    int n = snprintf(tmpl, sizeof(tmpl), "%s/plink_nnz_r%d_%s_XXXXXX", scratch, rank, tag);
    if (n < 0 || (size_t)n >= sizeof(tmpl)) {
        return -1;
    }
    int fd = mkstemp(tmpl);
    if (fd >= 0) {
        unlink(tmpl);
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
 * 1A. NNZ-Balanced Split Estimator via Distributed Strided pread Sampling
 * ============================================================================ */

static uint64_t count_snp_nnz(
    const unsigned char *snp_buf,
    const MKL_INT N,
    const size_t bytes_per_snp
) {
    if (N <= 0 || bytes_per_snp == 0) return 0;

    const size_t full_bytes = (size_t)(N / 4);
    const size_t n_words    = full_bytes / sizeof(uint64_t);
    const size_t rem_bytes  = full_bytes % sizeof(uint64_t);

    uint64_t nnz = 0;

    const uint64_t *words = (const uint64_t *)snp_buf;
    for (size_t w = 0; w < n_words; ++w) {
        nnz += (uint64_t)__builtin_popcountll(words[w] & 0xAAAAAAAAAAAAAAAAULL);
    }

    const unsigned char *tail_ptr = snp_buf + n_words * sizeof(uint64_t);
    for (size_t b = 0; b < rem_bytes; ++b) {
        nnz += (uint64_t)__builtin_popcount((unsigned int)(tail_ptr[b] & 0xAAu));
    }

    const MKL_INT tail_samples = N % 4;
    if (tail_samples > 0) {
        uint8_t valid_mask = (uint8_t)(0xAAu & ((1u << (tail_samples * 2)) - 1u));
        nnz += (uint64_t)__builtin_popcount((unsigned int)(snp_buf[full_bytes] & valid_mask));
    }

    return nnz;
}

static int compute_nnz_balanced_splits(
    const int fd, const MKL_INT N, const MKL_INT M_global,
    const size_t bytes_per_snp, const int rank, const int world_size,
    const char *log_dir, MKL_INT *out_j_start, MKL_INT *out_j_end
) {
    if (M_global <= 0 || world_size <= 0) {
        *out_j_start = 0;
        *out_j_end   = 0;
        return 0;
    }

    CPUTimer step_timer;
    double   step_dt = 0.0;

    cpu_timer_init(&step_timer, "NNZ Sampling Pread");
    const MKL_INT stride      = (M_global > NNZ_SAMPLE_TARGET) ? (M_global / NNZ_SAMPLE_TARGET) : 1;
    const MKL_INT num_samples = (M_global + stride - 1) / stride;

    MKL_INT s_start = 0, s_end = 0;
    get_start_end(num_samples, rank, world_size, &s_start, &s_end);
    const MKL_INT local_samples = (s_end > s_start) ? (s_end - s_start) : 0;

    uint64_t *local_weights = (local_samples > 0)
        ? (uint64_t *)malloc((size_t)local_samples * sizeof(uint64_t))
        : NULL;
    unsigned char *snp_buf = (local_samples > 0)
        ? (unsigned char *)aligned_alloc_64(bytes_per_snp)
        : NULL;

    if (local_samples > 0 && (!local_weights || !snp_buf)) {
        free(local_weights);
        if (snp_buf) mkl_free(snp_buf);
        return -4;
    }

    for (MKL_INT idx = 0; idx < local_samples; ++idx) {
        const MKL_INT j      = (s_start + idx) * stride;
        const off_t   offset = 3 + (off_t)j * (off_t)bytes_per_snp;

        size_t bytes_read = 0;
        while (bytes_read < bytes_per_snp) {
            ssize_t ret = pread(
                fd, snp_buf + bytes_read,
                bytes_per_snp - bytes_read,
                offset + (off_t)bytes_read
            );
            if (ret <= 0) {
                free(local_weights);
                mkl_free(snp_buf);
                return -5;
            }
            bytes_read += (size_t)ret;
        }

        local_weights[idx] = count_snp_nnz(snp_buf, N, bytes_per_snp) + 1ULL;
    }

    if (snp_buf) mkl_free(snp_buf);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02b_load_plink_nnz_pread", step_dt);

    cpu_timer_init(&step_timer, "NNZ Sampling Allgather");
    uint64_t *all_weights = (uint64_t *)malloc((size_t)num_samples * sizeof(uint64_t));
    int      *recvcounts  = (int *)malloc((size_t)world_size * sizeof(int));
    int      *displs      = (int *)malloc((size_t)world_size * sizeof(int));

    if (!all_weights || !recvcounts || !displs) {
        free(local_weights);
        free(all_weights);
        free(recvcounts);
        free(displs);
        return -4;
    }

    for (int r = 0; r < world_size; ++r) {
        MKL_INT rs = 0, re = 0;
        get_start_end(num_samples, r, world_size, &rs, &re);
        recvcounts[r] = (int)(re - rs);
        displs[r]     = (int)rs;
    }

    MPI_Allgatherv(
        local_weights, (int)local_samples, MPI_UINT64_T,
        all_weights, recvcounts, displs, MPI_UINT64_T,
        MPI_COMM_WORLD
    );

    free(local_weights);
    free(recvcounts);
    free(displs);

    double *cum_w = (double *)malloc(((size_t)num_samples + 1) * sizeof(double));
    if (!cum_w) {
        free(all_weights);
        return -4;
    }

    cum_w[0] = 0.0;
    for (MKL_INT s = 0; s < num_samples; ++s) {
        const MKL_INT j0      = s * stride;
        const MKL_INT j1      = (j0 + stride < M_global) ? (j0 + stride) : M_global;
        const MKL_INT seg_len = j1 - j0;
        cum_w[s + 1] = cum_w[s] + (double)all_weights[s] * (double)seg_len;
    }
    free(all_weights);

    const double total_w = cum_w[num_samples];

    MKL_INT prev_cut = 0;
    MKL_INT my_start = 0;
    MKL_INT my_end   = M_global;

    for (int r = 1; r <= world_size; ++r) {
        MKL_INT cut = M_global;
        if (r < world_size && total_w > 0.0) {
            const double target = total_w * ((double)r / (double)world_size);

            MKL_INT lo = 0, hi = num_samples - 1;
            while (lo < hi) {
                MKL_INT mid = lo + (hi - lo) / 2;
                if (cum_w[mid + 1] < target) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            const MKL_INT j0      = lo * stride;
            const MKL_INT j1      = (j0 + stride < M_global) ? (j0 + stride) : M_global;
            const MKL_INT seg_len = j1 - j0;
            const double  seg_w   = cum_w[lo + 1] - cum_w[lo];
            const double  frac    = (seg_w > 0.0) ? ((target - cum_w[lo]) / seg_w) : 0.0;

            cut = j0 + (MKL_INT)(frac * (double)seg_len + 0.5);
            if (cut < prev_cut) cut = prev_cut;
            if (cut > M_global) cut = M_global;
        }

        if (r - 1 == rank) {
            my_start = prev_cut;
            my_end   = cut;
        }
        prev_cut = cut;
    }

    free(cum_w);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02c_load_plink_nnz_allgather", step_dt);

    *out_j_start = my_start;
    *out_j_end   = my_end;
    return 0;
}

/* ============================================================================
 * 1B. Build Local X^T (M_local x N) Sequentially from Rank's .bed Slice
 * ============================================================================ */

static int build_local_xt_from_bed_nnz(
    const int rank, const char *log_dir,
    const unsigned char *raw_buf, void *mapped_base, const size_t map_len,
    const MKL_INT N, const MKL_INT M_local, const int64_t local_nnz_64,
    const bool use_heap_xt, LocalCsrMatrix *out_xt
) {
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer step_timer;
    cpu_timer_init(&step_timer, "Load Pass 2 Xt CSR");

#ifdef POSIX_MADV_SEQUENTIAL
    posix_madvise(mapped_base, map_len, POSIX_MADV_SEQUENTIAL);
#endif

    const MKL_INT local_nnz       = (MKL_INT)local_nnz_64;
    const size_t  nnz_alloc_elems = (local_nnz_64 > 0) ? (size_t)local_nnz_64 : 1;
    const size_t  row_ptr_bytes   = ((size_t)M_local + 1) * sizeof(MKL_INT);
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

        if (local_nnz_64 == 0) {
            col_ind[0] = 0;
            values[0]  = 0.0;
        }

        MKL_INT write_idx = 0;
        row_ptr[0] = 0;

        for (MKL_INT j = 0; j < M_local; ++j) {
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

        out_xt->rows          = M_local;
        out_xt->cols          = N;
        out_xt->nnz           = local_nnz;
        out_xt->row_ptr       = row_ptr;
        out_xt->col_ind       = col_ind;
        out_xt->values        = values;
        out_xt->is_mmap       = 0;
        out_xt->row_ptr_bytes = row_ptr_bytes;
        out_xt->col_ind_bytes = col_ind_bytes;
        out_xt->values_bytes  = values_bytes;
    } else {
        int fd_rp  = open_unlinked_scratch_fd(rank, "xt_nnz_rowptr");
        int fd_ci  = open_unlinked_scratch_fd(rank, "xt_nnz_colind");
        int fd_val = open_unlinked_scratch_fd(rank, "xt_nnz_values");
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
        for (MKL_INT j = 0; j < M_local && !io_err; ++j) {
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

        if (!io_err && local_nnz_64 == 0) {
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

        out_xt->rows          = M_local;
        out_xt->cols          = N;
        out_xt->nnz           = local_nnz;
        out_xt->row_ptr       = rp_map;
        out_xt->col_ind       = ci_map;
        out_xt->values        = val_map;
        out_xt->is_mmap       = 1;
        out_xt->row_ptr_bytes = row_ptr_bytes;
        out_xt->col_ind_bytes = col_ind_bytes;
        out_xt->values_bytes  = values_bytes;
    }

    double step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02e_load_plink_pass2_csr", step_dt);
    return 0;
}

/* ============================================================================
 * 1C. Build Local X (N x M_local) from X^T via Sample Strip-Mining
 * ============================================================================ */

static int build_local_x_from_xt_stripmined(
    const int rank, const char *log_dir,
    const LocalCsrMatrix *Xt, const bool use_heap_x,
    const size_t per_rank_ram, LocalCsrMatrix *out_x
) {
    memset(out_x, 0, sizeof(*out_x));

    CPUTimer step_timer;
    cpu_timer_init(&step_timer, "Build Local X CSR from Xt");

    const MKL_INT N            = Xt->cols;
    const MKL_INT M_local      = Xt->rows;
    const MKL_INT local_nnz    = Xt->nnz;
    const int64_t local_nnz_64 = (int64_t)local_nnz;

    const size_t nnz_alloc_elems = (local_nnz_64 > 0) ? (size_t)local_nnz_64 : 1;
    const size_t row_ptr_bytes   = ((size_t)N + 1) * sizeof(MKL_INT);
    const size_t col_ind_bytes   = nnz_alloc_elems * sizeof(MKL_INT);
    const size_t values_bytes    = nnz_alloc_elems * sizeof(double);

    const MKL_INT *row_ptr_T = Xt->row_ptr;
    const MKL_INT *col_ind_T = Xt->col_ind;
    const double  *values_T  = Xt->values;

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

        if (local_nnz_64 == 0) {
            col_ind[0] = 0;
            values[0]  = 0.0;
        }

        for (int64_t p = 0; p < local_nnz_64; ++p) {
            row_counts[col_ind_T[p]]++;
        }

        row_ptr[0] = 0;
        for (MKL_INT i = 0; i < N; ++i) {
            row_ptr[i + 1] = row_ptr[i] + row_counts[i];
            curr_pos[i]    = row_ptr[i];
        }
        free(row_counts);

        for (MKL_INT j = 0; j < M_local; ++j) {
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
        out_x->cols          = M_local;
        out_x->nnz           = local_nnz;
        out_x->row_ptr       = row_ptr;
        out_x->col_ind       = col_ind;
        out_x->values        = values;
        out_x->is_mmap       = 0;
        out_x->row_ptr_bytes = row_ptr_bytes;
        out_x->col_ind_bytes = col_ind_bytes;
        out_x->values_bytes  = values_bytes;

        double step_dt = cpu_timer_destroy(&step_timer);
        time_tracker_log(rank, log_dir, "02f_build_x_from_xt_csr", step_dt);
        return 0;
    }

    int fd_rp  = open_unlinked_scratch_fd(rank, "x_nnz_rowptr");
    int fd_ci  = open_unlinked_scratch_fd(rank, "x_nnz_colind");
    int fd_val = open_unlinked_scratch_fd(rank, "x_nnz_values");
    if (fd_rp < 0 || fd_ci < 0 || fd_val < 0) {
        if (fd_rp  >= 0) close(fd_rp);
        if (fd_ci  >= 0) close(fd_ci);
        if (fd_val >= 0) close(fd_val);
        cpu_timer_destroy(&step_timer);
        return -4;
    }

    size_t strip_budget = (per_rank_ram > 0) ? (per_rank_ram / 4) : (32ULL * 1024ULL * 1024ULL);
    if (strip_budget > 64ULL * 1024ULL * 1024ULL) strip_budget = 64ULL * 1024ULL * 1024ULL;
    if (strip_budget < 2ULL * 1024ULL * 1024ULL)  strip_budget = 2ULL * 1024ULL * 1024ULL;

    double avg_nnz_per_sample = (N > 0) ? ((double)local_nnz_64 / (double)N) : 0.0;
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

        for (MKL_INT j = 0; j < M_local; ++j) {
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

            for (MKL_INT j = 0; j < M_local; ++j) {
                int64_t r_start = (int64_t)row_ptr_T[j];
                int64_t r_end   = (int64_t)row_ptr_T[j + 1];
                int64_t p       = lower_bound_mkl(col_ind_T, r_start, r_end, i0);
                while (p < r_end && col_ind_T[p] < i1) {
                    MKL_INT local_i = col_ind_T[p] - i0;
                    MKL_INT idx     = strip_curr_pos[local_i]++;
                    strip_ci[idx]   = j;
                    strip_val[idx]  = values_T[p];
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
        if (Xt->is_mmap && local_nnz_64 > 0) {
            advise_mmap_range(col_ind_T, (size_t)local_nnz_64 * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
            advise_mmap_range(values_T,  (size_t)local_nnz_64 * sizeof(double),  POSIX_MADV_DONTNEED);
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
        if (!io_err && local_nnz_64 == 0) {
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
    out_x->cols          = M_local;
    out_x->nnz           = local_nnz;
    out_x->row_ptr       = rp_map;
    out_x->col_ind       = ci_map;
    out_x->values        = val_map;
    out_x->is_mmap       = 1;
    out_x->row_ptr_bytes = row_ptr_bytes;
    out_x->col_ind_bytes = col_ind_bytes;
    out_x->values_bytes  = values_bytes;

    double step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02f_build_x_from_xt_csr", step_dt);
    return 0;
}

/* ============================================================================
 * 1D. NNZ-Balanced Distributed PLINK Loader Producing Dual Local CSR
 * ============================================================================ */

static int load_plink_dual_csr_split_m_nnz(
    const char *prefix, const char *log_dir,
    const int rank, const int world_size, const int d,
    double *load_time, MKL_INT *out_N,
    MKL_INT *out_M_local, MKL_INT *out_M_glob,
    LocalCsrMatrix *out_x, LocalCsrMatrix *out_xt
) {
    memset(out_x,  0, sizeof(*out_x));
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time nnz-balanced dual_csr");

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    /* --- STEP 1: Parse global N and M on Rank 0 --- */
    cpu_timer_init(&step_timer, "Load Meta Bcast");
    if (rank == 0) {
        snprintf(path_buf, sizeof(path_buf), "%s/data.fam", prefix);
        N = count_file_lines(path_buf);

        snprintf(path_buf, sizeof(path_buf), "%s/data.bim", prefix);
        M_global = count_file_lines(path_buf);
    }

    MPI_Bcast(&N, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M_global, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02a_load_plink_meta_bcast", step_dt);

    if (N <= 0 || M_global <= 0) {
        cpu_timer_destroy(&timer);
        return -1;
    }

    /* --- STEP 2: Open .bed, Validate Header & Global File Size --- */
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

    const size_t bytes_per_snp  = ((size_t)N + 3) / 4;
    const off_t  expected_bytes = 3 + (off_t)M_global * (off_t)bytes_per_snp;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < expected_bytes) {
        close(fd);
        cpu_timer_destroy(&timer);
        return -5;
    }

    /* --- STEP 3: Compute NNZ-Balanced Column Range [j_start, j_end) --- */
    MKL_INT j_start = 0, j_end = 0;
    int split_err = compute_nnz_balanced_splits(
        fd, N, M_global, bytes_per_snp,
        rank, world_size, log_dir, &j_start, &j_end
    );
    if (split_err != 0) {
        close(fd);
        cpu_timer_destroy(&timer);
        return split_err;
    }

    const MKL_INT M_local = (j_end > j_start) ? (j_end - j_start) : 0;

    /* Synchronize RAM measurement across all ranks */
    MPI_Barrier(MPI_COMM_WORLD);

    if (M_local == 0) {
        close(fd);
        MKL_INT *rp_x  = (MKL_INT *)calloc((size_t)N + 1, sizeof(MKL_INT));
        MKL_INT *rp_xt = (MKL_INT *)calloc(1, sizeof(MKL_INT));
        if (!rp_x || !rp_xt) {
            free(rp_x);
            free(rp_xt);
            cpu_timer_destroy(&timer);
            return -4;
        }

        out_x->rows    = N;
        out_x->cols    = 0;
        out_x->row_ptr = rp_x;

        out_xt->rows    = 0;
        out_xt->cols    = N;
        out_xt->row_ptr = rp_xt;

        *load_time   = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

        *out_N       = N;
        *out_M_glob  = M_global;
        *out_M_local = 0;
        return 0;
    }

    /* --- STEP 4: Page-Aligned Read-Only mmap of Contiguous Slice [j_start, j_end) --- */
    const off_t  byte_offset = 3 + (off_t)j_start * (off_t)bytes_per_snp;
    const size_t local_bytes = (size_t)M_local * bytes_per_snp;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    const off_t  page_mask      = ~(off_t)(page_size - 1);
    const off_t  aligned_offset = byte_offset & page_mask;
    const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
    const size_t map_len        = local_bytes + page_delta;

    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
    close(fd);
    if (mapped == MAP_FAILED) {
        cpu_timer_destroy(&timer);
        return -4;
    }

#ifdef POSIX_MADV_SEQUENTIAL
    posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    const unsigned char *raw_buf = (const unsigned char *)mapped + page_delta;

    /* --- STEP 5: Pass 1 — Scalar NNZ Popcount (Zero Auxiliary Arrays) --- */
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
    int64_t       local_nnz_64 = 0;

    for (MKL_INT j = 0; j < M_local; ++j) {
        const size_t snp_off = (size_t)j * bytes_per_snp;
        const unsigned char *snp_ptr = raw_buf + snp_off;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            local_nnz_64 += byte_nnz_lut[snp_ptr[b]];
        }

        if (tail_base < N) {
            uint8_t last_byte = snp_ptr[full_bytes];
            for (MKL_INT i = tail_base; i < N; ++i) {
                local_nnz_64 += (last_byte >> ((i - tail_base) * 2 + 1)) & 0x01;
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
    time_tracker_log(rank, log_dir, "02d_load_plink_pass1_nnz", step_dt);

    /* --- STEP 6: Choose Heap vs Disk-Backed mmap per Matrix using Node RAM --- */
    const int    raw_local_ranks   = get_local_node_ranks();
    const int    local_ranks       = (raw_local_ranks > 0) ? raw_local_ranks : 1;
    const size_t avail_ram         = get_available_ram_bytes();
    const size_t per_rank_ram      = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;

    const size_t nnz_alloc_elems   = (local_nnz_64 > 0) ? (size_t)local_nnz_64 : 1;
    const size_t nnz_payload_bytes = nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double));
    const size_t csr_xt_bytes      = ((size_t)M_local + 1) * sizeof(MKL_INT) + nnz_payload_bytes;
    const size_t csr_x_bytes       = ((size_t)N + 1) * sizeof(MKL_INT) + nnz_payload_bytes;

    const size_t d_sz = (d > 0) ? (size_t)d : 1;
    const size_t power_work_bytes =
        ((size_t)N * d_sz + (size_t)M_local * d_sz + d_sz * d_sz) * sizeof(double);

    const bool use_heap_xt = (per_rank_ram == 0) ||
        ((csr_xt_bytes + power_work_bytes) <= (size_t)((double)per_rank_ram * 0.45));
    const bool use_heap_x  = (per_rank_ram == 0) ||
        (((use_heap_xt ? csr_xt_bytes : 0) + csr_x_bytes + power_work_bytes) <=
         (size_t)((double)per_rank_ram * 0.55));

    int err = build_local_xt_from_bed_nnz(
        rank, log_dir, raw_buf, mapped, map_len,
        N, M_local, local_nnz_64, use_heap_xt, out_xt
    );

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    munmap(mapped, map_len);

    if (err != 0) {
        local_csr_free(out_xt);
        cpu_timer_destroy(&timer);
        return err;
    }

    err = build_local_x_from_xt_stripmined(
        rank, log_dir, out_xt, use_heap_x, per_rank_ram, out_x
    );
    if (err != 0) {
        local_csr_free(out_x);
        local_csr_free(out_xt);
        cpu_timer_destroy(&timer);
        return err;
    }

    *load_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

    *out_N       = N;
    *out_M_glob  = M_global;
    *out_M_local = M_local;
    return 0;
}

/* ============================================================================
 * 2. Main Distributed Entrypoint: run_split_m_nnz
 * ============================================================================ */

int run_split_m_nnz_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
) {
    CPUTimer stage_timer;
    double   stage_dt = 0.0;

    mem_tracker_log(rank, log_dir, "01_start");
    time_tracker_init(rank, log_dir);

    MKL_INT        N = 0, M_global = 0, M_local = 0;
    LocalCsrMatrix X_loc, Xt_loc;

    int err_data = load_plink_dual_csr_split_m_nnz(
        read_prefix, log_dir, rank, world_size, d,
        load_data_time, &N, &M_local, &M_global,
        &X_loc, &Xt_loc
    );

    mem_tracker_log(rank, log_dir, "03_after_load_plink");

    if (err_data) {
        local_csr_free(&X_loc);
        local_csr_free(&Xt_loc);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return err_data;
    }

    if (N > (MKL_INT)INT32_MAX) {
        fprintf(stderr, "[Rank %d] Sample count N=%lld exceeds int32_t limit\n",
                rank, (long long)N);
        local_csr_free(&X_loc);
        local_csr_free(&Xt_loc);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    const MKL_INT local_nnz = X_loc.nnz;

    /* Report NNZ balance across ranks */
    cpu_timer_init(&stage_timer, "NNZ Balance Reduce");
    MKL_INT min_nnz = 0, max_nnz = 0, global_nnz = 0;
    MPI_Reduce(&local_nnz, &min_nnz,    1, MPI_MKL_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_nnz, &max_nnz,    1, MPI_MKL_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "03_nnz_balance_reduce", stage_dt);

    if (rank == 0) {
        double mean_nnz  = (double)global_nnz / (double)world_size;
        double imbalance = (mean_nnz > 0.0) ? ((double)max_nnz / mean_nnz) : 1.0;
        printf("NNZ-balanced partition: min_nnz=%lld, max_nnz=%lld, max/mean=%.3f\n",
               (long long)min_nnz, (long long)max_nnz, imbalance);
    }

    /* Allocate compact int32_t K_nb (N_local x num_K_nbs) */
    cpu_timer_init(&stage_timer, "Alloc K_nb");
    MKL_INT N_start = 0, N_end = 0;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    const MKL_INT N_local    = (N_end > N_start) ? (N_end - N_start) : 0;
    const size_t  k_nb_bytes = (size_t)N_local * (size_t)num_K_nbs * sizeof(int32_t);

    if (k_nb_bytes > 0) {
        const int    raw_local_ranks = get_local_node_ranks();
        const int    local_ranks     = (raw_local_ranks > 0) ? raw_local_ranks : 1;
        const size_t avail_ram       = get_available_ram_bytes();
        const size_t per_rank_ram    = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && k_nb_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] K_nb (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, k_nb_bytes, per_rank_ram);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    int32_t *K_nb = (k_nb_bytes > 0)
        ? (int32_t *)aligned_alloc_64(k_nb_bytes)
        : NULL;
    if (k_nb_bytes > 0 && !K_nb) {
        fprintf(stderr, "[Rank %d] Failed to allocate K_nb (%zu bytes)\n", rank, k_nb_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "03a_alloc_K_nb");
    time_tracker_log(rank, log_dir, "03a_alloc_K_nb", stage_dt);

    /* Execute Power Iteration (all NON_TRANSPOSE via utils_2.c) + kNN */
    cpu_timer_init(&stage_timer, "Calculate split_m_nnz");
    calculate_dual_csr_split_m(
        N, M_local, M_global, rank, world_size, d,
        n_iter, num_K_nbs,
        X_loc.row_ptr,  X_loc.col_ind,  X_loc.values,  X_loc.is_mmap,
        Xt_loc.row_ptr, Xt_loc.col_ind, Xt_loc.values, Xt_loc.is_mmap,
        log_dir, K_nb, block_power_time, knn_time, seed
    );
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_m_nnz");
    time_tracker_log(rank, log_dir, "07_calculate_split_m_nnz_total", stage_dt);

    /* Free/unmap both local CSRs before binary pwrite */
    local_csr_free(&X_loc);
    local_csr_free(&Xt_loc);

    int save_err = save_dist_mat_bin_i32_split_m(
        save_path, log_dir, N, seed, d,
        n_iter, num_K_nbs, K_nb, rank,
        world_size, save_time
    );

    if (K_nb) mkl_free(K_nb);

    *N_glob_out = N;
    *M_glob_out = M_global;
    *nnz_out    = global_nnz;

    mem_tracker_finish(rank, log_dir, world_size);
    time_tracker_finish(rank, log_dir, world_size);
    return save_err;
}
