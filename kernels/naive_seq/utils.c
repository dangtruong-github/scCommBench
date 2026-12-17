#define _XOPEN_SOURCE 700

#include "../kernels.h"
#include "utils.h"

int build_xt_from_bed(
    const unsigned char *raw_buf, void *mapped_base, const size_t map_len,
    const MKL_INT N, const MKL_INT M, const int64_t total_nnz_64,
    const bool use_heap_xt, const char *log_dir,
    LocalCsrMatrix *out_xt, const char *prefix_fd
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
        int fd_rp  = open_unlinked_scratch_fd(-1, "xt_rowptr", prefix_fd);
        int fd_ci  = open_unlinked_scratch_fd(-1, "xt_colind", prefix_fd);
        int fd_val = open_unlinked_scratch_fd(-1, "xt_values", prefix_fd);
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
