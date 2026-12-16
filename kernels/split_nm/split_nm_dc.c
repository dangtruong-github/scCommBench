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

#include "../kernels.h"
#include "utils.h"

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

/* Prototypes implemented in utils_4.c */
void calculate_dual_csr_split_nm(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT M_local,
    const MKL_INT sub_start_off, const MKL_INT sub_end_off,
    const int rank, const int world_size,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs,
    const MKL_INT *row_ptr_X, const MKL_INT *col_ind_X, const double *values_X, const int x_is_mmap,
    const MKL_INT *row_ptr_Xt, const MKL_INT *col_ind_Xt, const double *values_Xt, const int xt_is_mmap,
    const char *log_dir, int32_t *K_nb_sub,
    const Grid2D *grid,
    double *block_power_time, double *knn_time,
    const unsigned int seed
);

int save_dist_mat_bin_i32_split_nm(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT global_sub_start,
    const MKL_INT N_sub, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const int32_t *K_nb_sub,
    const int rank, double *save_time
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
    int n = snprintf(tmpl, sizeof(tmpl), "%s/plink_splitnm_r%d_%s_XXXXXX", scratch, rank, tag);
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
 * 1A. 2D Tile Staging Helper from PLINK .bed
 * ============================================================================ */

/**
 * Populates heap_buf (M_local * slice_bytes) with each local SNP's
 * 4-sample-aligned byte slice [b_start, b_end) via pread. Returns 1 on success.
 */
static int pread_2d_tile_to_heap(
    const int fd,
    unsigned char *heap_buf,
    const off_t col_byte_offset,
    const MKL_INT M_local,
    const size_t bytes_per_snp,
    const size_t b_start,
    const size_t slice_bytes
) {
    const size_t tile_bytes = (size_t)M_local * slice_bytes;

    if (slice_bytes == bytes_per_snp) {
        size_t total_read = 0;
        while (total_read < tile_bytes) {
            ssize_t r = pread(
                fd, heap_buf + total_read,
                tile_bytes - total_read,
                col_byte_offset + (off_t)total_read
            );
            if (r <= 0) return 0;
            total_read += (size_t)r;
        }
        return 1;
    }

    if (bytes_per_snp < 65536ULL) {
        const size_t target_stage = 4ULL * 1024ULL * 1024ULL;
        MKL_INT snps_per_chunk = (MKL_INT)(target_stage / bytes_per_snp);
        if (snps_per_chunk < 1) snps_per_chunk = 1;
        if (snps_per_chunk > M_local) snps_per_chunk = M_local;

        unsigned char *stage_buf = (unsigned char *)malloc((size_t)snps_per_chunk * bytes_per_snp);
        if (stage_buf) {
            for (MKL_INT j0 = 0; j0 < M_local; j0 += snps_per_chunk) {
                const MKL_INT cnt         = (j0 + snps_per_chunk < M_local) ? snps_per_chunk : (M_local - j0);
                const size_t  chunk_bytes = (size_t)cnt * bytes_per_snp;
                const off_t   chunk_off   = col_byte_offset + (off_t)j0 * (off_t)bytes_per_snp;

                size_t chunk_read = 0;
                while (chunk_read < chunk_bytes) {
                    ssize_t r = pread(
                        fd, stage_buf + chunk_read,
                        chunk_bytes - chunk_read,
                        chunk_off + (off_t)chunk_read
                    );
                    if (r <= 0) {
                        free(stage_buf);
                        return 0;
                    }
                    chunk_read += (size_t)r;
                }

                for (MKL_INT k = 0; k < cnt; ++k) {
                    memcpy(
                        heap_buf + (size_t)(j0 + k) * slice_bytes,
                        stage_buf + (size_t)k * bytes_per_snp + b_start,
                        slice_bytes
                    );
                }
            }
            free(stage_buf);
            return 1;
        }
    }

    for (MKL_INT j = 0; j < M_local; ++j) {
        const off_t    snp_off  = col_byte_offset + (off_t)j * (off_t)bytes_per_snp + (off_t)b_start;
        unsigned char *dst_ptr  = heap_buf + (size_t)j * slice_bytes;
        size_t         snp_read = 0;

        while (snp_read < slice_bytes) {
            ssize_t r = pread(
                fd, dst_ptr + snp_read,
                slice_bytes - snp_read,
                snp_off + (off_t)snp_read
            );
            if (r <= 0) return 0;
            snp_read += (size_t)r;
        }
    }
    return 1;
}

/* ============================================================================
 * 1B. Build Local X^T (M_local x N_local) Sequentially from 2D .bed Tile
 * ============================================================================ */

static int build_local_xt_from_bed_nm(
    const int rank, const char *log_dir,
    const unsigned char *base_buf, const size_t snp_stride,
    const bool allow_bed_evict,
    const MKL_INT N_local, const MKL_INT M_local,
    const MKL_INT full_bytes, const bool has_tail,
    const int64_t local_nnz_64, const bool use_heap_xt,
    LocalCsrMatrix *out_xt
) {
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer step_timer;
    cpu_timer_init(&step_timer, "Load Pass 2 Xt CSR (2D)");

    const MKL_INT local_nnz       = (MKL_INT)local_nnz_64;
    const size_t  nnz_alloc_elems = (local_nnz_64 > 0) ? (size_t)local_nnz_64 : 1;
    const size_t  row_ptr_bytes   = ((size_t)M_local + 1) * sizeof(MKL_INT);
    const size_t  col_ind_bytes   = nnz_alloc_elems * sizeof(MKL_INT);
    const size_t  values_bytes    = nnz_alloc_elems * sizeof(double);
    const MKL_INT tail_local_base = full_bytes * 4;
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
            const size_t snp_off = (size_t)j * snp_stride;
            const unsigned char *snp_slice = base_buf + snp_off;

            for (MKL_INT b = 0; b < full_bytes; ++b) {
                uint8_t byte = snp_slice[b];
                if ((byte & 0xAA) == 0) continue;

                MKL_INT li = b * 4;
                uint8_t b0 = byte & 0x03;
                uint8_t b1 = (byte >> 2) & 0x03;
                uint8_t b2 = (byte >> 4) & 0x03;
                uint8_t b3 = (byte >> 6) & 0x03;

                if (b0 & 0x02) {
                    col_ind[write_idx] = li;
                    values[write_idx]  = GENO_LUT[b0];
                    write_idx++;
                }
                if (b1 & 0x02) {
                    col_ind[write_idx] = li + 1;
                    values[write_idx]  = GENO_LUT[b1];
                    write_idx++;
                }
                if (b2 & 0x02) {
                    col_ind[write_idx] = li + 2;
                    values[write_idx]  = GENO_LUT[b2];
                    write_idx++;
                }
                if (b3 & 0x02) {
                    col_ind[write_idx] = li + 3;
                    values[write_idx]  = GENO_LUT[b3];
                    write_idx++;
                }
            }

            if (has_tail) {
                uint8_t last_byte = snp_slice[full_bytes];
                for (MKL_INT li = tail_local_base; li < N_local; ++li) {
                    uint8_t bits = (last_byte >> ((li - tail_local_base) * 2)) & 0x03;
                    if (bits & 0x02) {
                        col_ind[write_idx] = li;
                        values[write_idx]  = GENO_LUT[bits];
                        write_idx++;
                    }
                }
            }

            row_ptr[j + 1] = write_idx;

#ifdef POSIX_MADV_DONTNEED
            if (allow_bed_evict && (snp_off - last_evicted >= evict_stride)) {
                advise_mmap_range(base_buf + last_evicted, snp_off - last_evicted, POSIX_MADV_DONTNEED);
                last_evicted = snp_off;
            }
#endif
        }

        out_xt->rows          = M_local;
        out_xt->cols          = N_local;
        out_xt->nnz           = local_nnz;
        out_xt->row_ptr       = row_ptr;
        out_xt->col_ind       = col_ind;
        out_xt->values        = values;
        out_xt->is_mmap       = 0;
        out_xt->row_ptr_bytes = row_ptr_bytes;
        out_xt->col_ind_bytes = col_ind_bytes;
        out_xt->values_bytes  = values_bytes;
    } else {
        int fd_rp  = open_unlinked_scratch_fd(rank, "xt_rowptr");
        int fd_ci  = open_unlinked_scratch_fd(rank, "xt_colind");
        int fd_val = open_unlinked_scratch_fd(rank, "xt_values");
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
            const size_t snp_off = (size_t)j * snp_stride;
            const unsigned char *snp_slice = base_buf + snp_off;

            for (MKL_INT b = 0; b < full_bytes; ++b) {
                uint8_t byte = snp_slice[b];
                if ((byte & 0xAA) == 0) continue;

                MKL_INT li = b * 4;
                uint8_t bits_arr[4] = {
                    (uint8_t)(byte & 0x03),
                    (uint8_t)((byte >> 2) & 0x03),
                    (uint8_t)((byte >> 4) & 0x03),
                    (uint8_t)((byte >> 6) & 0x03)
                };

                for (int lane = 0; lane < 4; ++lane) {
                    if (bits_arr[lane] & 0x02) {
                        ci_stage[nnz_cnt]  = li + lane;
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

            if (!io_err && has_tail) {
                uint8_t last_byte = snp_slice[full_bytes];
                for (MKL_INT li = tail_local_base; li < N_local; ++li) {
                    uint8_t bits = (last_byte >> ((li - tail_local_base) * 2)) & 0x03;
                    if (bits & 0x02) {
                        ci_stage[nnz_cnt]  = li;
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
            if (allow_bed_evict && (snp_off - last_evicted >= evict_stride)) {
                advise_mmap_range(base_buf + last_evicted, snp_off - last_evicted, POSIX_MADV_DONTNEED);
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
        out_xt->cols          = N_local;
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
    time_tracker_log(rank, log_dir, "02b_load_plink_pass2_csr", step_dt);
    return 0;
}

/* ============================================================================
 * 1C. Build Local X (N_local x M_local) from X^T via Sample Strip-Mining
 * ============================================================================ */

static int build_local_x_from_xt_stripmined_nm(
    const int rank, const char *log_dir,
    const LocalCsrMatrix *Xt, const bool use_heap_x,
    const size_t per_rank_ram, LocalCsrMatrix *out_x
) {
    memset(out_x, 0, sizeof(*out_x));

    CPUTimer step_timer;
    cpu_timer_init(&step_timer, "Build Local X CSR from Xt (2D)");

    const MKL_INT N_local      = Xt->cols;
    const MKL_INT M_local      = Xt->rows;
    const MKL_INT local_nnz    = Xt->nnz;
    const int64_t local_nnz_64 = (int64_t)local_nnz;

    const size_t nnz_alloc_elems = (local_nnz_64 > 0) ? (size_t)local_nnz_64 : 1;
    const size_t row_ptr_bytes   = ((size_t)N_local + 1) * sizeof(MKL_INT);
    const size_t col_ind_bytes   = nnz_alloc_elems * sizeof(MKL_INT);
    const size_t values_bytes    = nnz_alloc_elems * sizeof(double);

    const MKL_INT *row_ptr_T = Xt->row_ptr;
    const MKL_INT *col_ind_T = Xt->col_ind;
    const double  *values_T  = Xt->values;

    /* Fast path: Local X fits in per-rank heap RAM -> single linear transpose */
    if (use_heap_x) {
        MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N_local, sizeof(MKL_INT));
        MKL_INT *row_ptr    = (MKL_INT *)malloc(row_ptr_bytes);
        MKL_INT *col_ind    = (MKL_INT *)malloc(col_ind_bytes);
        double  *values     = (double *)malloc(values_bytes);
        MKL_INT *curr_pos   = (MKL_INT *)malloc((size_t)N_local * sizeof(MKL_INT));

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
        for (MKL_INT li = 0; li < N_local; ++li) {
            row_ptr[li + 1] = row_ptr[li] + row_counts[li];
            curr_pos[li]    = row_ptr[li];
        }
        free(row_counts);

        for (MKL_INT j = 0; j < M_local; ++j) {
            int64_t r_start = (int64_t)row_ptr_T[j];
            int64_t r_end   = (int64_t)row_ptr_T[j + 1];
            for (int64_t p = r_start; p < r_end; ++p) {
                MKL_INT li   = col_ind_T[p];
                MKL_INT idx  = curr_pos[li]++;
                col_ind[idx] = j;
                values[idx]  = values_T[p];
            }
        }
        free(curr_pos);

        out_x->rows          = N_local;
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
        time_tracker_log(rank, log_dir, "02c_build_x_from_xt_csr", step_dt);
        return 0;
    }

    /* Low-RAM path: Local-sample strip-mining into unlinked disk-backed mmap files */
    int fd_rp  = open_unlinked_scratch_fd(rank, "x_rowptr");
    int fd_ci  = open_unlinked_scratch_fd(rank, "x_colind");
    int fd_val = open_unlinked_scratch_fd(rank, "x_values");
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

    double avg_nnz_per_sample = (N_local > 0) ? ((double)local_nnz_64 / (double)N_local) : 0.0;
    double est_bytes_per_sample =
        3.0 * (double)sizeof(MKL_INT) +
        1.5 * avg_nnz_per_sample * (double)(sizeof(MKL_INT) + sizeof(double));
    if (est_bytes_per_sample < 32.0) est_bytes_per_sample = 32.0;

    MKL_INT S_strip = (MKL_INT)((double)strip_budget / est_bytes_per_sample);
    if (S_strip < 64)      S_strip = 64;
    if (S_strip > N_local) S_strip = N_local;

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

    for (MKL_INT i0 = 0; i0 < N_local && !io_err; i0 += S_strip) {
        MKL_INT i1     = (i0 + S_strip < N_local) ? (i0 + S_strip) : N_local;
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

    out_x->rows          = N_local;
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
    time_tracker_log(rank, log_dir, "02c_build_x_from_xt_csr", step_dt);
    return 0;
}

/* ============================================================================
 * 1D. 2D Checkerboard PLINK Loader Producing Dual Local CSR (X_loc and X_loc^T)
 * ============================================================================ */

static int load_plink_dual_csr_split_nm(
    const char *prefix, const char *log_dir,
    const Grid2D *grid, const MKL_INT N,
    const MKL_INT M_global, const int d,
    double *load_time,
    MKL_INT *out_N_start, MKL_INT *out_N_end,
    MKL_INT *out_M_local,
    LocalCsrMatrix *out_x, LocalCsrMatrix *out_xt
) {
    memset(out_x,  0, sizeof(*out_x));
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time split_nm dual_csr");

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    char path_buf[512];

    /* --- STEP 1: Compute 2D Row and Column Partitions --- */
    MKL_INT N_start = 0, N_end = 0;
    get_row_range_4aligned(N, grid->row_id, grid->P_r, &N_start, &N_end);
    const MKL_INT N_local = N_end - N_start;

    MKL_INT j_start = 0, j_end = 0;
    get_contiguous_range(M_global, grid->col_id, grid->P_c, &j_start, &j_end);
    const MKL_INT M_local = j_end - j_start;

    /* Synchronize RAM measurement across ranks before any large alloc */
    MPI_Barrier(MPI_COMM_WORLD);

    if (N_local == 0 || M_local == 0) {
        MKL_INT *rp_x  = (MKL_INT *)calloc((size_t)N_local + 1, sizeof(MKL_INT));
        MKL_INT *rp_xt = (MKL_INT *)calloc((size_t)M_local + 1, sizeof(MKL_INT));
        if (!rp_x || !rp_xt) {
            free(rp_x);
            free(rp_xt);
            cpu_timer_destroy(&timer);
            return -4;
        }

        out_x->rows    = N_local;
        out_x->cols    = M_local;
        out_x->row_ptr = rp_x;

        out_xt->rows    = M_local;
        out_xt->cols    = N_local;
        out_xt->row_ptr = rp_xt;

        *load_time   = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

        *out_N_start = N_start;
        *out_N_end   = N_end;
        *out_M_local = M_local;
        return 0;
    }

    const size_t bytes_per_snp  = ((size_t)N + 3) / 4;
    const off_t  byte_offset    = 3 + (off_t)j_start * (off_t)bytes_per_snp;
    const size_t col_span_bytes = (size_t)M_local * bytes_per_snp;

    /* --- STEP 2: Open .bed, Validate Header & Size, and Select RAM vs mmap --- */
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
    if (fstat(fd, &st) != 0 || st.st_size < byte_offset + (off_t)col_span_bytes) {
        close(fd);
        cpu_timer_destroy(&timer);
        return -5;
    }

    const int    raw_local_ranks = get_local_node_ranks();
    const int    local_ranks     = (raw_local_ranks > 0) ? raw_local_ranks : 1;
    const size_t avail_ram       = get_available_ram_bytes();
    const size_t per_rank_ram    = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;

    const MKL_INT b_start     = N_start / 4;
    const MKL_INT b_end       = (N_end + 3) / 4;
    const size_t  slice_bytes = (size_t)(b_end - b_start);
    const size_t  tile_bytes  = (size_t)M_local * slice_bytes;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    const bool multi_page_snp = (bytes_per_snp > (size_t)(2 * page_size));

    unsigned char       *heap_buf   = NULL;
    void                *mapped     = MAP_FAILED;
    size_t               map_len    = 0;
    const unsigned char *raw_buf    = NULL;
    const unsigned char *base_buf   = NULL;
    size_t               snp_stride = bytes_per_snp;
    int                  use_ram    = (per_rank_ram > 0) &&
                                      (tile_bytes <= (size_t)((double)per_rank_ram * 0.35));

    if (use_ram) {
        heap_buf = (unsigned char *)malloc(tile_bytes);
        if (heap_buf) {
            if (pread_2d_tile_to_heap(fd, heap_buf, byte_offset, M_local, bytes_per_snp, (size_t)b_start, slice_bytes)) {
                base_buf   = heap_buf;
                snp_stride = slice_bytes;
            } else {
                free(heap_buf);
                heap_buf = NULL;
                use_ram  = 0;
            }
        } else {
            use_ram = 0;
        }
    }

    if (!use_ram) {
        const off_t  page_mask      = ~(off_t)(page_size - 1);
        const off_t  aligned_offset = byte_offset & page_mask;
        const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
        map_len                     = col_span_bytes + page_delta;

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
        if (mapped == MAP_FAILED) {
            close(fd);
            cpu_timer_destroy(&timer);
            return -4;
        }

        if (multi_page_snp) {
#ifdef POSIX_MADV_RANDOM
            posix_madvise(mapped, map_len, POSIX_MADV_RANDOM);
#endif
        } else {
#ifdef POSIX_MADV_SEQUENTIAL
            posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
        }

        raw_buf    = (const unsigned char *)mapped + page_delta;
        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;
    }
    close(fd);

    /* --- STEP 3: Pass 1 — Scalar NNZ Popcount (Zero Auxiliary Arrays) --- */
    cpu_timer_init(&step_timer, "Load Pass 1 Scalar NNZ (2D)");

    uint8_t byte_nnz_lut[256];
    for (int b = 0; b < 256; ++b) {
        byte_nnz_lut[b] = (uint8_t)(
            ((b >> 1) & 0x01) +
            ((b >> 3) & 0x01) +
            ((b >> 5) & 0x01) +
            ((b >> 7) & 0x01)
        );
    }

    const bool    has_tail        = (N_end == N) && ((N % 4) != 0);
    const MKL_INT full_bytes      = has_tail ? (b_end - b_start - 1) : (b_end - b_start);
    const MKL_INT tail_local_base = full_bytes * 4;
    int64_t       local_nnz_64    = 0;

    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_slice = base_buf + (size_t)j * snp_stride;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            local_nnz_64 += byte_nnz_lut[snp_slice[b]];
        }

        if (has_tail) {
            uint8_t last_byte = snp_slice[full_bytes];
            for (MKL_INT li = tail_local_base; li < N_local; ++li) {
                local_nnz_64 += (last_byte >> ((li - tail_local_base) * 2 + 1)) & 0x01;
            }
        }
    }

    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02a_load_plink_pass1_nnz", step_dt);

    /* --- STEP 4: Choose Heap vs Disk-Backed mmap per Matrix using Node RAM --- */
    const size_t nnz_alloc_elems   = (local_nnz_64 > 0) ? (size_t)local_nnz_64 : 1;
    const size_t nnz_payload_bytes = nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double));
    const size_t csr_xt_bytes      = ((size_t)M_local + 1) * sizeof(MKL_INT) + nnz_payload_bytes;
    const size_t csr_x_bytes       = ((size_t)N_local + 1) * sizeof(MKL_INT) + nnz_payload_bytes;

    const size_t d_sz = (d > 0) ? (size_t)d : 1;
    const size_t power_work_bytes =
        ((size_t)N_local * d_sz + (size_t)M_local * d_sz + d_sz * d_sz) * sizeof(double);

    /* If holding heap_buf leaves too little RAM for Xt/X + V_local, drop cache & fallback to mmap */
    if (heap_buf && per_rank_ram > 0 &&
        (tile_bytes + csr_xt_bytes + power_work_bytes) > (size_t)((double)per_rank_ram * 0.65)) {
        free(heap_buf);
        heap_buf = NULL;
        use_ram  = 0;

        int fd2 = open(path_buf, O_RDONLY);
        if (fd2 < 0) {
            cpu_timer_destroy(&timer);
            return -2;
        }

        const off_t  page_mask      = ~(off_t)(page_size - 1);
        const off_t  aligned_offset = byte_offset & page_mask;
        const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
        map_len                     = col_span_bytes + page_delta;

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd2, aligned_offset);
        close(fd2);
        if (mapped == MAP_FAILED) {
            cpu_timer_destroy(&timer);
            return -4;
        }

        if (multi_page_snp) {
#ifdef POSIX_MADV_RANDOM
            posix_madvise(mapped, map_len, POSIX_MADV_RANDOM);
#endif
        } else {
#ifdef POSIX_MADV_SEQUENTIAL
            posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
        }

        raw_buf    = (const unsigned char *)mapped + page_delta;
        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;
    }

    const size_t active_bed_heap = heap_buf ? tile_bytes : 0;
    const bool use_heap_xt = (per_rank_ram == 0) ||
        ((active_bed_heap + csr_xt_bytes + power_work_bytes) <=
         (size_t)((double)per_rank_ram * 0.45));
    const bool use_heap_x  = (per_rank_ram == 0) ||
        (((use_heap_xt ? csr_xt_bytes : 0) + csr_x_bytes + power_work_bytes) <=
         (size_t)((double)per_rank_ram * 0.55));

    const bool allow_bed_evict = (!use_ram) && multi_page_snp;

    int err = build_local_xt_from_bed_nm(
        rank, log_dir, base_buf, snp_stride, allow_bed_evict,
        N_local, M_local, full_bytes, has_tail,
        local_nnz_64, use_heap_xt, out_xt
    );

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, map_len);

    if (err != 0) {
        local_csr_free(out_xt);
        cpu_timer_destroy(&timer);
        return err;
    }

    err = build_local_x_from_xt_stripmined_nm(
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

    *out_N_start = N_start;
    *out_N_end   = N_end;
    *out_M_local = M_local;
    return 0;
}

/* ============================================================================
 * 2. Main Distributed Entrypoint: run_split_nm
 * ============================================================================ */

int run_split_nm_dual_csr(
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

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    /* 1. Parse global dimensions on Rank 0 and build 2D process grid */
    cpu_timer_init(&stage_timer, "Meta Bcast & 2D Grid Init");
    if (rank == 0) {
        snprintf(path_buf, sizeof(path_buf), "%s/data.fam", read_prefix);
        N = count_file_lines(path_buf);

        snprintf(path_buf, sizeof(path_buf), "%s/data.bim", read_prefix);
        M_global = count_file_lines(path_buf);
    }

    MPI_Bcast(&N, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M_global, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);

    if (N <= 0 || M_global <= 0) {
        cpu_timer_destroy(&stage_timer);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return -1;
    }

    if (N > (MKL_INT)INT32_MAX) {
        fprintf(stderr, "[Rank %d] Sample count N=%lld exceeds int32_t limit\n",
                rank, (long long)N);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    Grid2D grid;
    init_2d_grid(rank, world_size, N, M_global, &grid);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "01a_meta_bcast_grid_init", stage_dt);

    if (rank == 0) {
        printf("Initialized 2D process grid: %d x %d (P_r=%d, P_c=%d)\n",
               grid.P_r, grid.P_c, grid.P_r, grid.P_c);
    }

    /* 2. Load 2D Dual CSR (X_loc and Xt_loc) via RAM cache / .bed mmap */
    MKL_INT        N_start = 0, N_end = 0, M_local = 0;
    LocalCsrMatrix X_loc, Xt_loc;

    int err_data = load_plink_dual_csr_split_nm(
        read_prefix, log_dir, &grid, N,
        M_global, d, load_data_time,
        &N_start, &N_end, &M_local,
        &X_loc, &Xt_loc
    );

    mem_tracker_log(rank, log_dir, "03_after_load_plink");

    if (err_data) {
        local_csr_free(&X_loc);
        local_csr_free(&Xt_loc);
        free_2d_grid(&grid);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return err_data;
    }

    const MKL_INT N_local   = (N_end > N_start) ? (N_end - N_start) : 0;
    const MKL_INT local_nnz = X_loc.nnz;

    printf("Running rank=%d/%d [grid (%d,%d)] with tile %lld x %lld (nnz=%lld)\n",
           rank, world_size, grid.row_id, grid.col_id,
           (long long)N_local, (long long)M_local, (long long)local_nnz);

    /* 3. Sub-partition [N_start, N_end) across col_id in [0, P_c) for zero-duplication kNN */
    cpu_timer_init(&stage_timer, "Alloc K_nb_sub");
    MKL_INT sub_start_off = 0, sub_end_off = 0;
    get_contiguous_range(N_local, grid.col_id, grid.P_c, &sub_start_off, &sub_end_off);
    const MKL_INT N_sub      = sub_end_off - sub_start_off;
    const size_t  k_nb_bytes = (N_sub > 0) ? ((size_t)N_sub * (size_t)num_K_nbs * sizeof(int32_t)) : 0;

    if (k_nb_bytes > 0) {
        const int    raw_local_ranks = get_local_node_ranks();
        const int    local_ranks     = (raw_local_ranks > 0) ? raw_local_ranks : 1;
        const size_t avail_ram       = get_available_ram_bytes();
        const size_t per_rank_ram    = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && k_nb_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] K_nb_sub (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, k_nb_bytes, per_rank_ram);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    int32_t *K_nb_sub = (k_nb_bytes > 0)
        ? (int32_t *)aligned_alloc_64(k_nb_bytes)
        : NULL;
    if (k_nb_bytes > 0 && !K_nb_sub) {
        fprintf(stderr, "[Rank %d] Failed to allocate K_nb_sub (%zu bytes)\n", rank, k_nb_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "03b_alloc_K_nb_sub");
    time_tracker_log(rank, log_dir, "03b_alloc_K_nb_sub", stage_dt);

    /* 4. Execute 2D Block Power Iteration (all NON_TRANSPOSE) + 2D kNN */
    cpu_timer_init(&stage_timer, "Calculate split_nm");
    calculate_dual_csr_split_nm(
        N, N_start, N_end, M_local,
        sub_start_off, sub_end_off,
        rank, world_size, d, n_iter, num_K_nbs,
        X_loc.row_ptr,  X_loc.col_ind,  X_loc.values,  X_loc.is_mmap,
        Xt_loc.row_ptr, Xt_loc.col_ind, Xt_loc.values, Xt_loc.is_mmap,
        log_dir, K_nb_sub, &grid,
        block_power_time, knn_time, seed
    );
    const double calc_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_nm");
    time_tracker_log(rank, log_dir, "07_calculate_split_nm_total", calc_dt);

    /* Free/unmap both local CSRs before binary pwrite */
    local_csr_free(&X_loc);
    local_csr_free(&Xt_loc);

    /* 5. Parallel pwrite of disjoint [N_start + sub_start_off, N_start + sub_end_off) slices */
    int save_err = save_dist_mat_bin_i32_split_nm(
        save_path, log_dir, N, N_start + sub_start_off, N_sub,
        seed, d, n_iter, num_K_nbs, K_nb_sub, rank, save_time
    );

    cpu_timer_init(&stage_timer, "Global NNZ Allreduce");
    MKL_INT global_nnz = 0;
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "08c_global_nnz_allreduce", stage_dt);

    if (K_nb_sub) mkl_free(K_nb_sub);
    free_2d_grid(&grid);

    *N_glob_out = N;
    *M_glob_out = M_global;
    *nnz_out    = global_nnz;

    mem_tracker_finish(rank, log_dir, world_size);
    time_tracker_finish(rank, log_dir, world_size);
    return save_err;
}
