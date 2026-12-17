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

#ifdef _OPENMP
#include <omp.h>
#endif

/* Density thresholds for switching a tile from CSR sparse path to dense dgemm */
#define XT_DGEMM_DENSITY_THRESH 0.15
#define XT_DGEMM_SMALL_D_THRESH 0.50

static int load_plink_xt_csr(
    const char *prefix, const char *log_dir,
    const int d, double *load_time, LocalCsrMatrix *out_xt
) {
    memset(out_xt, 0, sizeof(*out_xt));

    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time xt_csr");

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

    /* --- STEP 4: Decide heap vs disk-backed mmap for X^T (no X allocated) --- */
    const size_t nnz_alloc_elems   = (total_nnz_64 > 0) ? (size_t)total_nnz_64 : 1;
    const size_t nnz_payload_bytes = nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double));
    const size_t csr_xt_bytes      = ((size_t)M + 1) * sizeof(MKL_INT) + nnz_payload_bytes;

    const size_t d_sz = (d > 0) ? (size_t)d : 1;
    /* U + U_work + Ut_R (no full M x d matrix V needed in U-space streaming) */
    const size_t power_work_bytes =
        (2ULL * (size_t)N * d_sz + d_sz * d_sz) * sizeof(double);

    const size_t avail_ram = get_available_ram_bytes();
    const bool use_heap_xt = (avail_ram == 0) ||
        ((csr_xt_bytes + power_work_bytes) <= (size_t)((double)avail_ram * 0.55));

    int err = build_xt_from_bed(
        raw_buf, mapped, map_len, N, M, total_nnz_64,
        use_heap_xt, log_dir, out_xt, "plink_tp"
    );

    mem_tracker_log(0, log_dir, "02_load_plink_before_munmap");
    munmap(mapped, map_len);

    if (err != 0) {
        local_csr_free(out_xt);
        cpu_timer_destroy(&timer);
        return err;
    }

    *load_time = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "02_load_plink_total", *load_time);
    return 0;
}

/* ============================================================================
 * 2. Single-Pass X^T-Only Block Power Iteration (No Transpose)
 *    - U-space iteration: U_next = sum_tile X_tile * (X_tile^T * U)
 *    - Backward cblas_dgemm on unpacked row tile when density >= threshold
 *      (reusing the hot dense tile for forward GEMM)
 *    - Sparse tiles: fused TLS CSR loop when thread-local U fits, else
 *      NON_TRANSPOSE mkl_sparse_d_mm (backward) + sample-partitioned
 *      scatter-add (forward)
 *    - Final pass tracks G = V^T V to return U = X * V_orth = U_next * R^{-1}
 * ============================================================================ */

static void factor_gram_cholesky(const int d, double *G) {
    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, G, d);
    if (info != 0) {
        for (int k = 0; k < d; ++k) {
            G[(size_t)k * (size_t)d + (size_t)k] += 1e-12;
        }
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, G, d);
    }
}

static void apply_cholesky_rinv(const MKL_INT N, const int d, double *U, double *Ut_R) {
    if (N <= 0 || d <= 0) return;
    factor_gram_cholesky(d, Ut_R);
    cblas_dtrsm(
        CblasRowMajor, CblasRight, CblasUpper,
        CblasNoTrans, CblasNonUnit,
        N, d,
        1.0, Ut_R, d,
        U, d
    );
}

static void orthonormalize_u(const MKL_INT N, const int d, double *U, double *Ut_R) {
    if (N <= 0 || d <= 0) return;
    cblas_dgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        d, d, N,
        1.0, U, d,
        U, d,
        0.0, Ut_R, d
    );
    apply_cholesky_rinv(N, d, U, Ut_R);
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

static void block_power_iter_xt_only(
    const MKL_INT N, const MKL_INT M, const int d,
    const int n_iter, const LocalCsrMatrix *Xt,
    const char *log_dir, double *U,
    unsigned int random_state
) {
    if (N <= 0 || d <= 0) return;

    const size_t d_sz     = (size_t)d;
    const size_t nd_elems = (size_t)N * d_sz;
    const size_t dd_elems = d_sz * d_sz;
    if (M <= 0 || !Xt || !Xt->row_ptr) {
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    const MKL_INT *row_ptr_T = Xt->row_ptr;
    const MKL_INT *col_ind_T = Xt->col_ind;
    const double  *values_T  = Xt->values;

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init U");

    const int64_t total_nnz = (int64_t)row_ptr_T[M] - (int64_t)row_ptr_T[0];
    if (total_nnz <= 0) {
        cpu_timer_destroy(&timer);
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    const size_t csr_xt_bytes = ((size_t)M + 1) * sizeof(MKL_INT) +
                                (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));

    const size_t avail_ram   = get_available_ram_bytes();
    const bool   ooc_Xt      = Xt->is_mmap || ((avail_ram > 0) && (csr_xt_bytes > avail_ram / 2));
    const MKL_INT stream_tile = ooc_Xt ? compute_safe_row_tile(M, csr_xt_bytes, avail_ram) : M;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    /* Required U-space work buffers (replaces full M x d matrix V) */
    const size_t u_work_bytes = (nd_elems + dd_elems) * sizeof(double);
    if (avail_ram > 0 && u_work_bytes > avail_ram) {
        fprintf(stderr, "U_work + Ut_R (%zu bytes) exceeds available RAM (%zu bytes)\n",
                u_work_bytes, avail_ram);
        exit(1);
    }

    double *U_work = (double *)aligned_alloc_64(nd_elems * sizeof(double));
    double *Ut_R   = (double *)aligned_alloc_64(dd_elems * sizeof(double));
    if (!U_work || !Ut_R) {
        fprintf(stderr, "Failed to allocate U_work / Ut_R (%zu bytes)\n", u_work_bytes);
        if (U_work) mkl_free(U_work);
        if (Ut_R)   mkl_free(Ut_R);
        exit(1);
    }

    /* Size V_tile (b_sub x d) and optional Xt_dense (b_sub x N) for backward dgemm */
    size_t cur_avail_ram = get_available_ram_bytes();
    size_t v_tile_budget = (cur_avail_ram > 0) ? (cur_avail_ram / 16) : (32ULL * 1024ULL * 1024ULL);
    if (v_tile_budget > 32ULL * 1024ULL * 1024ULL) v_tile_budget = 32ULL * 1024ULL * 1024ULL;
    const size_t v_row_bytes = d_sz * sizeof(double);
    MKL_INT v_tile_rows = (MKL_INT)(v_tile_budget / v_row_bytes);
    if (v_tile_rows < 1)    v_tile_rows = 1;
    if (v_tile_rows > 4096) v_tile_rows = 4096;
    if (v_tile_rows > M)    v_tile_rows = M;

    size_t dense_budget = (cur_avail_ram > 0) ? (cur_avail_ram / 8) : (64ULL * 1024ULL * 1024ULL);
    if (dense_budget > 64ULL * 1024ULL * 1024ULL) dense_budget = 64ULL * 1024ULL * 1024ULL;
    const size_t row_dense_bytes = (size_t)N * sizeof(double);

    MKL_INT dense_tile_rows = 0;
    double *Xt_dense        = NULL;
    if (row_dense_bytes > 0 && row_dense_bytes <= dense_budget) {
        dense_tile_rows = (MKL_INT)(dense_budget / row_dense_bytes);
        if (dense_tile_rows > 4096)        dense_tile_rows = 4096;
        if (dense_tile_rows > M)           dense_tile_rows = M;
        if (dense_tile_rows > v_tile_rows) dense_tile_rows = v_tile_rows;

        if (dense_tile_rows > 0) {
            const size_t dense_bytes = (size_t)dense_tile_rows * row_dense_bytes;
            Xt_dense = (double *)aligned_alloc_64(dense_bytes);
            if (!Xt_dense) {
                dense_tile_rows = 0;
            }
        }
    }

    /* Optional thread-local U buffers for fused single-loop sparse Xt processing */
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif

    bool    use_tls_u   = false;
    int     eff_threads = 1;
    double *U_tls       = NULL;
    double *G_tls       = NULL;
    size_t  tls_g_bytes = 0;

    if (max_threads >= 2) {
        cur_avail_ram = get_available_ram_bytes();
        size_t tls_budget = (cur_avail_ram > 0) ? (cur_avail_ram / 4) : (256ULL * 1024ULL * 1024ULL);
        if (tls_budget > 512ULL * 1024ULL * 1024ULL) tls_budget = 512ULL * 1024ULL * 1024ULL;

        const size_t per_u_bytes = nd_elems * sizeof(double);
        const size_t per_g_bytes = dd_elems * sizeof(double);
        if (per_u_bytes > 0 && tls_budget >= per_u_bytes + 2ULL * per_g_bytes) {
            size_t extra_copies = (tls_budget - per_g_bytes) / (per_u_bytes + per_g_bytes);
            int cand_threads = (int)(extra_copies + 1);
            if (cand_threads > max_threads) cand_threads = max_threads;

            /* Only use TLS path when we keep at least half the threads active;
             * otherwise the zero-extra-RAM sample-partitioned path uses all threads. */
            if (cand_threads >= 2 && cand_threads >= (max_threads + 1) / 2) {
                size_t alloc_u = (size_t)(cand_threads - 1) * per_u_bytes;
                size_t alloc_g = (size_t)cand_threads * per_g_bytes;
                U_tls = (double *)aligned_alloc_64(alloc_u);
                G_tls = (double *)aligned_alloc_64(alloc_g);
                if (U_tls && G_tls) {
                    use_tls_u   = true;
                    eff_threads = cand_threads;
                    tls_g_bytes = alloc_g;
                } else {
                    if (U_tls) mkl_free(U_tls);
                    if (G_tls) mkl_free(G_tls);
                    U_tls = NULL;
                    G_tls = NULL;
                }
            }
        }
    }

    double *V_tile = NULL;
    if (dense_tile_rows > 0 || !use_tls_u) {
        const size_t v_tile_bytes = (size_t)v_tile_rows * v_row_bytes;
        V_tile = (double *)aligned_alloc_64(v_tile_bytes);
        if (!V_tile) {
            if (use_tls_u) {
                /* Keep running using the fused sparse TLS path */
                if (Xt_dense) {
                    mkl_free(Xt_dense);
                    Xt_dense = NULL;
                }
                dense_tile_rows = 0;
            } else {
                fprintf(stderr, "Failed to allocate V_tile (%zu bytes)\n", v_tile_bytes);
                if (Xt_dense) mkl_free(Xt_dense);
                mkl_free(U_work);
                mkl_free(Ut_R);
                exit(1);
            }
        }
    }

    /* Initialize U (N x d) with standard normal entries and orthonormalize */
    VSLStreamStatePtr stream;
    vslNewStream(&stream, VSL_BRNG_MT19937, random_state);
    const size_t max_vsl_chunk = 1ULL << 29;
    for (size_t offset = 0; offset < nd_elems; offset += max_vsl_chunk) {
        MKL_INT count = (MKL_INT)((nd_elems - offset < max_vsl_chunk) ? (nd_elems - offset) : max_vsl_chunk);
        vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, U + offset, 0.0, 1.0);
    }
    vslDeleteStream(&stream);

    orthonormalize_u(N, d, U, Ut_R);

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(0, log_dir, "03b_power_init_U");
    time_tracker_log(0, log_dir, "03b_power_init_U", dt);

    const double dgemm_thresh = (d >= 4) ? XT_DGEMM_DENSITY_THRESH : XT_DGEMM_SMALL_D_THRESH;
    const MKL_INT sub_step = (dense_tile_rows > 0 && dense_tile_rows < v_tile_rows)
        ? dense_tile_rows
        : v_tile_rows;

    MKL_INT S_blk = (N + max_threads - 1) / max_threads;
    if (S_blk > 4096) S_blk = 4096;
    if (S_blk < 64)   S_blk = 64;
    if (S_blk > N)    S_blk = N;

    double *U_cur  = U;
    double *U_next = U_work;

    /* Passes 0 .. n_iter-1 orthonormalize U; pass n_iter produces PC scores X * V_orth */
    for (int iter = 0; iter <= n_iter; ++iter) {
        const bool is_final_pass = (iter == n_iter);
        cpu_timer_init(&iter_timer, is_final_pass ? "Step 5: Final Xt Projection" : "Power Iteration");

        memset(U_next, 0, nd_elems * sizeof(double));
        if (is_final_pass) {
            memset(Ut_R, 0, dd_elems * sizeof(double));
        }

        bool tls_dirty   = false;
        bool g_tls_dirty = false;

        double unpack_sec    = 0.0;
        double bwd_dgemm_sec = 0.0;
        double bwd_spmm_sec  = 0.0;
        double fwd_sec       = 0.0;
        double fused_sec     = 0.0;

        for (MKL_INT c0 = 0; c0 < M; c0 += stream_tile) {
            const MKL_INT b_stream = (M - c0 < stream_tile) ? (M - c0) : stream_tile;
            const MKL_INT c1       = c0 + b_stream;

#ifdef POSIX_MADV_WILLNEED
            if (Xt->is_mmap && c1 < M) {
                const MKL_INT b_next     = (M - c1 < stream_tile) ? (M - c1) : stream_tile;
                const MKL_INT c2         = c1 + b_next;
                const int64_t next_start = (int64_t)row_ptr_T[c1];
                const int64_t next_nnz   = (int64_t)row_ptr_T[c2] - next_start;
                if (next_nnz > 0) {
                    advise_mmap_range(col_ind_T + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                    advise_mmap_range(values_T  + next_start, (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                }
            }
#endif

            const int64_t stream_start = (int64_t)row_ptr_T[c0];
            const int64_t stream_nnz   = (int64_t)row_ptr_T[c1] - stream_start;

            if (stream_nnz > 0) {
                for (MKL_INT s0 = c0; s0 < c1; s0 += sub_step) {
                    const MKL_INT b_sub   = (c1 - s0 < sub_step) ? (c1 - s0) : sub_step;
                    const MKL_INT s1      = s0 + b_sub;
                    const int64_t sub_nnz = (int64_t)row_ptr_T[s1] - (int64_t)row_ptr_T[s0];
                    if (sub_nnz <= 0) continue;

                    const double sub_density = (double)sub_nnz / ((double)b_sub * (double)N);
                    const bool   use_dgemm   = (dense_tile_rows > 0) && (sub_density >= dgemm_thresh);

                    if (use_dgemm) {
                        /* Unpack CSR sub-tile into row-major dense buffer (parallel first-touch) */
                        cpu_timer_init(&timer, "Unpack Xt Dense Tile");
                        #pragma omp parallel for schedule(static)
                        for (MKL_INT r = 0; r < b_sub; ++r) {
                            const MKL_INT j       = s0 + r;
                            const int64_t r_start = (int64_t)row_ptr_T[j];
                            const int64_t r_end   = (int64_t)row_ptr_T[j + 1];
                            double *dst = Xt_dense + (size_t)r * (size_t)N;
                            memset(dst, 0, row_dense_bytes);
                            for (int64_t p = r_start; p < r_end; ++p) {
                                dst[col_ind_T[p]] = values_T[p];
                            }
                        }
                        unpack_sec += cpu_timer_destroy(&timer);

                        /* Backward dgemm: V_tile = Xt_dense * U_cur (NoTrans, NoTrans) */
                        cpu_timer_init(&timer, "Backward dgemm (Xt * U)");
                        cblas_dgemm(
                            CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            b_sub, d, N,
                            1.0, Xt_dense, N,
                            U_cur, d,
                            0.0, V_tile, d
                        );
                        if (is_final_pass) {
                            cblas_dgemm(
                                CblasRowMajor, CblasTrans, CblasNoTrans,
                                d, d, b_sub,
                                1.0, V_tile, d,
                                V_tile, d,
                                1.0, Ut_R, d
                            );
                        }
                        bwd_dgemm_sec += cpu_timer_destroy(&timer);

                        /* Forward dgemm: U_next += Xt_dense^T * V_tile (operand flag only, no copy) */
                        cpu_timer_init(&timer, "Forward dgemm (Xt^T * V_tile)");
                        cblas_dgemm(
                            CblasRowMajor, CblasTrans, CblasNoTrans,
                            N, d, b_sub,
                            1.0, Xt_dense, N,
                            V_tile, d,
                            1.0, U_next, d
                        );
                        fwd_sec += cpu_timer_destroy(&timer);
                    } else if (use_tls_u) {
                        /* Fused sparse CSR loop over Xt rows (no transpose, zero atomics) */
                        cpu_timer_init(&timer, "Fused Sparse Xt Pass");
                        if (!tls_dirty) {
                            #pragma omp parallel for schedule(static) num_threads(eff_threads)
                            for (int t = 0; t < eff_threads - 1; ++t) {
                                memset(U_tls + (size_t)t * nd_elems, 0, nd_elems * sizeof(double));
                            }
                            tls_dirty = true;
                        }
                        if (is_final_pass && !g_tls_dirty) {
                            memset(G_tls, 0, tls_g_bytes);
                            g_tls_dirty = true;
                        }

                        #pragma omp parallel num_threads(eff_threads)
                        {
                            int tid = 0;
#ifdef _OPENMP
                            tid = omp_get_thread_num();
#endif
                            double *u_loc = (tid == 0)
                                ? U_next
                                : (U_tls + (size_t)(tid - 1) * nd_elems);
                            double *g_loc = G_tls + (size_t)tid * dd_elems;

                            double v_stack[128];
                            double *v_row = (d <= 128)
                                ? v_stack
                                : (double *)malloc(d_sz * sizeof(double));
                            if (!v_row) {
                                fprintf(stderr, "Failed to allocate thread-local v_row (%zu bytes)\n",
                                        d_sz * sizeof(double));
                                exit(1);
                            }

                            #pragma omp for schedule(guided)
                            for (MKL_INT j = s0; j < s1; ++j) {
                                const int64_t r_start = (int64_t)row_ptr_T[j];
                                const int64_t r_end   = (int64_t)row_ptr_T[j + 1];
                                if (r_start == r_end) continue;

                                memset(v_row, 0, d_sz * sizeof(double));
                                for (int64_t p = r_start; p < r_end; ++p) {
                                    const double val = values_T[p];
                                    const double *u_row = U_cur + (size_t)col_ind_T[p] * d_sz;
                                    #pragma omp simd
                                    for (int k = 0; k < d; ++k) {
                                        v_row[k] += val * u_row[k];
                                    }
                                }

                                if (is_final_pass) {
                                    for (int k1 = 0; k1 < d; ++k1) {
                                        const double v1 = v_row[k1];
                                        double *g_row = g_loc + (size_t)k1 * d_sz;
                                        #pragma omp simd
                                        for (int k2 = k1; k2 < d; ++k2) {
                                            g_row[k2] += v1 * v_row[k2];
                                        }
                                    }
                                }

                                for (int64_t p = r_start; p < r_end; ++p) {
                                    const double val = values_T[p];
                                    double *un_row = u_loc + (size_t)col_ind_T[p] * d_sz;
                                    #pragma omp simd
                                    for (int k = 0; k < d; ++k) {
                                        un_row[k] += val * v_row[k];
                                    }
                                }
                            }

                            if (d > 128) free(v_row);
                        }
                        fused_sec += cpu_timer_destroy(&timer);
                    } else {
                        /* Low-RAM sparse path: NON_TRANSPOSE MKL SpMM backward */
                        cpu_timer_init(&timer, "Backward SpMM (Xt * U)");
                        sparse_matrix_t tile_Xt;
                        mkl_sparse_d_create_csr(
                            &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                            b_sub, N,
                            (MKL_INT *)(row_ptr_T + s0),
                            (MKL_INT *)(row_ptr_T + s0 + 1),
                            (MKL_INT *)col_ind_T,
                            (double *)values_T
                        );
                        mkl_sparse_d_mm(
                            SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_Xt, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, U_cur, d, d,
                            0.0, V_tile, d
                        );
                        mkl_sparse_destroy(tile_Xt);

                        if (is_final_pass) {
                            cblas_dgemm(
                                CblasRowMajor, CblasTrans, CblasNoTrans,
                                d, d, b_sub,
                                1.0, V_tile, d,
                                V_tile, d,
                                1.0, Ut_R, d
                            );
                        }
                        bwd_spmm_sec += cpu_timer_destroy(&timer);

                        /* Forward sample-partitioned scatter-add (no transpose, zero extra RAM) */
                        cpu_timer_init(&timer, "Forward Scatter-Add (Xt -> U_next)");
                        #pragma omp parallel for schedule(static)
                        for (MKL_INT i0 = 0; i0 < N; i0 += S_blk) {
                            const MKL_INT i1 = (N - i0 < S_blk) ? N : (i0 + S_blk);
                            for (MKL_INT r = 0; r < b_sub; ++r) {
                                const MKL_INT j       = s0 + r;
                                const int64_t r_start = (int64_t)row_ptr_T[j];
                                const int64_t r_end   = (int64_t)row_ptr_T[j + 1];
                                if (r_start == r_end) continue;

                                int64_t p = (i0 == 0)
                                    ? r_start
                                    : lower_bound_mkl(col_ind_T, r_start, r_end, i0);
                                if (p >= r_end || col_ind_T[p] >= i1) continue;

                                const double *v_row = V_tile + (size_t)r * d_sz;
                                while (p < r_end && col_ind_T[p] < i1) {
                                    const double val = values_T[p];
                                    double *un_row = U_next + (size_t)col_ind_T[p] * d_sz;
                                    #pragma omp simd
                                    for (int k = 0; k < d; ++k) {
                                        un_row[k] += val * v_row[k];
                                    }
                                    p++;
                                }
                            }
                        }
                        fwd_sec += cpu_timer_destroy(&timer);
                    }
                }
            }

#ifdef POSIX_MADV_DONTNEED
            if (Xt->is_mmap && stream_nnz > 0) {
                advise_mmap_range(col_ind_T + stream_start, (size_t)stream_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                advise_mmap_range(values_T  + stream_start, (size_t)stream_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
            }
#endif
        }

        if (tls_dirty) {
            cpu_timer_init(&timer, "Reduce TLS U_next");
            #pragma omp parallel for schedule(static)
            for (MKL_INT i = 0; i < N; ++i) {
                double *dst = U_next + (size_t)i * d_sz;
                for (int t = 0; t < eff_threads - 1; ++t) {
                    const double *src = U_tls + (size_t)t * nd_elems + (size_t)i * d_sz;
                    #pragma omp simd
                    for (int k = 0; k < d; ++k) {
                        dst[k] += src[k];
                    }
                }
            }
            fused_sec += cpu_timer_destroy(&timer);
        }

        if (is_final_pass && g_tls_dirty) {
            for (int t = 0; t < eff_threads; ++t) {
                const double *g_loc = G_tls + (size_t)t * dd_elems;
                for (int k1 = 0; k1 < d; ++k1) {
                    for (int k2 = k1; k2 < d; ++k2) {
                        Ut_R[(size_t)k1 * d_sz + (size_t)k2] += g_loc[(size_t)k1 * d_sz + (size_t)k2];
                    }
                }
            }
        }

        if (!is_final_pass) {
            if (unpack_sec > 0.0)    time_tracker_log_iter(0, log_dir, "04b_power_unpack_dense",   iter, unpack_sec);
            if (bwd_dgemm_sec > 0.0) time_tracker_log_iter(0, log_dir, "04c_power_backward_dgemm", iter, bwd_dgemm_sec);
            if (bwd_spmm_sec > 0.0)  time_tracker_log_iter(0, log_dir, "04c_power_backward_spmm",  iter, bwd_spmm_sec);
            if (fwd_sec > 0.0)       time_tracker_log_iter(0, log_dir, "04a_power_forward_spmm",   iter, fwd_sec);
            if (fused_sec > 0.0)     time_tracker_log_iter(0, log_dir, "04a_power_fused_xt",       iter, fused_sec);

            double *tmp = U_cur;
            U_cur  = U_next;
            U_next = tmp;

            cpu_timer_init(&timer, "Cholesky QR (U)");
            orthonormalize_u(N, d, U_cur, Ut_R);
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(0, log_dir, "04e_power_cholesky_qr", iter, dt);

            const double iter_dt = cpu_timer_destroy(&iter_timer);
            mem_tracker_log_iter(0, log_dir, "04_power_iter", iter);
            time_tracker_log_iter(0, log_dir, "04_power_iter_total", iter, iter_dt);
        } else {
            /* Scale U_next = X * V by R^{-1} (where R^T R = V^T V) so U = X * V_orth */
            apply_cholesky_rinv(N, d, U_next, Ut_R);
            U_cur = U_next;

            dt = cpu_timer_destroy(&iter_timer);
            time_tracker_log(0, log_dir, "04f_power_rayleigh_ritz_spmm", dt);
        }
    }

    if (U_cur != U) {
        memcpy(U, U_cur, nd_elems * sizeof(double));
    }

#ifdef POSIX_MADV_DONTNEED
    if (Xt->is_mmap) {
        advise_mmap_range(row_ptr_T, ((size_t)M + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(col_ind_T, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(values_T,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
    }
#endif

    mem_tracker_log(0, log_dir, "04b_power_before_free");
    if (V_tile)   mkl_free(V_tile);
    if (Xt_dense) mkl_free(Xt_dense);
    if (U_tls)    mkl_free(U_tls);
    if (G_tls)    mkl_free(G_tls);
    mkl_free(U_work);
    mkl_free(Ut_R);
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
 * 4. Main Entrypoint (signature preserved for kernels.h compatibility)
 * ============================================================================ */

int run_naive_seq_tp(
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

    /* 1. Build X^T (M x N) only, heap or disk-backed mmap (no X transposition) */
    LocalCsrMatrix Xt;
    int err_data = load_plink_xt_csr(read_prefix, log_dir, d, load_data_time, &Xt);
    mem_tracker_log(rank, log_dir, "03_after_load_plink");

    if (err_data) {
        local_csr_free(&Xt);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return err_data;
    }

    const MKL_INT M   = Xt.rows;
    const MKL_INT N   = Xt.cols;
    const MKL_INT nnz = Xt.nnz;

    if (N > (MKL_INT)INT32_MAX) {
        fprintf(stderr, "Sample count N=%lld exceeds int32_t limit\n", (long long)N);
        local_csr_free(&Xt);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return -4;
    }

    /* 2. Allocate U (N x d); defer K_nb until after power buffers and Xt are freed */
    cpu_timer_init(&stage_timer, "Alloc U");
    const size_t u_bytes = (N > 0 && d > 0) ? ((size_t)N * (size_t)d * sizeof(double)) : 0;
    if (u_bytes > 0) {
        const size_t avail_ram = get_available_ram_bytes();
        if (avail_ram > 0 && u_bytes > avail_ram) {
            fprintf(stderr, "U (%zu bytes) exceeds available RAM (%zu bytes)\n",
                    u_bytes, avail_ram);
            local_csr_free(&Xt);
            cpu_timer_destroy(&stage_timer);
            mem_tracker_finish(rank, log_dir, world_size);
            time_tracker_finish(rank, log_dir, world_size);
            exit(1);
        }
    }

    double *U = (u_bytes > 0) ? (double *)aligned_alloc_64(u_bytes) : NULL;
    if (u_bytes > 0 && !U) {
        fprintf(stderr, "Failed to allocate U (%zu bytes)\n", u_bytes);
        local_csr_free(&Xt);
        cpu_timer_destroy(&stage_timer);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        exit(1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);
    mem_tracker_log(rank, log_dir, "03a_calc_U_alloc");
    time_tracker_log(rank, log_dir, "03a_calc_U_alloc", stage_dt);

    /* 3. Execute single-pass X^T-only block power iteration (with backward dgemm) */
    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_xt_only(N, M, d, n_iter, &Xt, log_dir, U, seed);
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04_block_power_total", *block_power_time);

    /* Release X^T before kNN allocates distance tiles */
    local_csr_free(&Xt);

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
