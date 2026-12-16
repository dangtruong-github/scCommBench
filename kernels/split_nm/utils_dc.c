#define _XOPEN_SOURCE 700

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

/**
 * Globally orthonormalizes column-partitioned V_local (M_local x d, Row-Major)
 * across row_comm (size P_c) via distributed Cholesky QR:
 *   G = sum_{row_comm}(V_local^T * V_local) = R^T * R,  V_local <- V_local * R^{-1}
 */
static void orthonormalize_v_2d(
    const MKL_INT M_local, const int d,
    double *V_local, double *Vt_R, MPI_Comm row_comm
) {
    if (M_local > 0) {
        cblas_dgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans,
            d, d, M_local, 1.0, V_local, d, V_local, d, 0.0, Vt_R, d
        );
    } else {
        memset(Vt_R, 0, (size_t)d * (size_t)d * sizeof(double));
    }

    MPI_Allreduce(MPI_IN_PLACE, Vt_R, d * d, MPI_DOUBLE, MPI_SUM, row_comm);

    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    if (info != 0) {
        for (int k = 0; k < d; ++k) {
            Vt_R[(size_t)k * d + k] += 1e-12;
        }
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    }

    if (M_local > 0) {
        cblas_dtrsm(
            CblasRowMajor, CblasRight, CblasUpper,
            CblasNoTrans, CblasNonUnit,
            M_local, d, 1.0, Vt_R, d, V_local, d
        );
    }
}

static MKL_INT compute_safe_row_tile(
    const MKL_INT num_rows, const size_t csr_bytes, const size_t per_rank_ram
) {
    if (num_rows <= 0) return 1;
    size_t tile_budget = (per_rank_ram > 0) ? (per_rank_ram / 8) : (64ULL * 1024ULL * 1024ULL);
    if (tile_budget > 64ULL * 1024ULL * 1024ULL) tile_budget = 64ULL * 1024ULL * 1024ULL;
    if (tile_budget < 1024ULL * 1024ULL)         tile_budget = 1024ULL * 1024ULL;

    double avg_bytes_per_row = (double)csr_bytes / (double)num_rows;
    if (avg_bytes_per_row < 1.0) avg_bytes_per_row = 1.0;

    MKL_INT est_tile = (MKL_INT)((double)tile_budget / avg_bytes_per_row);
    if (est_tile < 1024) est_tile = 1024;
    return (num_rows < est_tile) ? num_rows : est_tile;
}

static void allreduce_sum_double_chunked(
    double *buf, size_t total_elems, MPI_Comm comm
) {
    const size_t max_chunk = (size_t)1 << 30; /* 1G doubles <= INT_MAX */
    size_t offset = 0;
    while (offset < total_elems) {
        size_t rem   = total_elems - offset;
        int    count = (rem > max_chunk) ? (int)max_chunk : (int)rem;
        MPI_Allreduce(MPI_IN_PLACE, buf + offset, count, MPI_DOUBLE, MPI_SUM, comm);
        offset += (size_t)count;
    }
}

/**
 * 2D Block Power Iteration using Dual Local CSR (X_loc and X_loc^T) for Checkerboard-Partitioned X.
 * X_loc has shape (N_local x M_local), Xt_loc has shape (M_local x N_local), U_local has shape (N_local x d).
 * Both forward (U_partial = X_loc * V_local) and backward (V_partial = X_loc^T * U_local) passes
 * execute exclusively via SPARSE_OPERATION_NON_TRANSPOSE with beta = 0.0.
 */
void block_power_iter_dual_csr_split_nm(
    const MKL_INT N_local, const MKL_INT M_local, const int d,
    const int n_iter,
    const MKL_INT *row_ptr_X, const MKL_INT *col_ind_X, const double *values_X, const int x_is_mmap,
    const MKL_INT *row_ptr_Xt, const MKL_INT *col_ind_Xt, const double *values_Xt, const int xt_is_mmap,
    const char *log_dir, double *U_local,
    const int col_id, MPI_Comm row_comm,
    MPI_Comm col_comm, unsigned int random_state
) {
    if (d <= 0) return;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const bool has_tile_data = (N_local > 0 && M_local > 0 && row_ptr_X != NULL && row_ptr_Xt != NULL);

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init V (2D)");

    const int64_t total_nnz = has_tile_data
        ? ((int64_t)row_ptr_X[N_local] - (int64_t)row_ptr_X[0])
        : 0;
    const size_t csr_x_bytes = has_tile_data
        ? (((size_t)N_local + 1) * sizeof(MKL_INT) +
           (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double)))
        : 0;
    const size_t csr_xt_bytes = has_tile_data
        ? (((size_t)M_local + 1) * sizeof(MKL_INT) +
           (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double)))
        : 0;

    const int    raw_local_ranks = get_local_node_ranks();
    const int    local_ranks     = (raw_local_ranks > 0) ? raw_local_ranks : 1;
    const size_t avail_ram       = get_available_ram_bytes();
    const size_t per_rank_ram    = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;

    const bool ooc_X  = has_tile_data && ((x_is_mmap != 0)  || ((per_rank_ram > 0) && (csr_x_bytes  > per_rank_ram / 2)));
    const bool ooc_Xt = has_tile_data && ((xt_is_mmap != 0) || ((per_rank_ram > 0) && (csr_xt_bytes > per_rank_ram / 2)));

    const MKL_INT row_tile_X  = ooc_X  ? compute_safe_row_tile(N_local, csr_x_bytes,  per_rank_ram) : N_local;
    const MKL_INT row_tile_Xt = ooc_Xt ? compute_safe_row_tile(M_local, csr_xt_bytes, per_rank_ram) : M_local;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    /* Persistent NON_TRANSPOSE MKL handles for heap-resident tile matrices */
    sparse_matrix_t X_handle  = NULL;
    sparse_matrix_t Xt_handle = NULL;

    if (has_tile_data && !ooc_X && total_nnz > 0) {
        mkl_sparse_d_create_csr(
            &X_handle, SPARSE_INDEX_BASE_ZERO,
            N_local, M_local,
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

    if (has_tile_data && !ooc_Xt && total_nnz > 0) {
        mkl_sparse_d_create_csr(
            &Xt_handle, SPARSE_INDEX_BASE_ZERO,
            M_local, N_local,
            (MKL_INT *)row_ptr_Xt,
            (MKL_INT *)(row_ptr_Xt + 1),
            (MKL_INT *)col_ind_Xt,
            (double *)values_Xt
        );
        mkl_sparse_set_mm_hint(
            Xt_handle, SPARSE_OPERATION_NON_TRANSPOSE, descr,
            SPARSE_LAYOUT_ROW_MAJOR, d, (n_iter > 0) ? n_iter : 1
        );
        mkl_sparse_optimize(Xt_handle);
    }

    /* Check per-rank node RAM budget before allocating V_local (M_local x d) and Vt_R (d x d) */
    const size_t v_elems          = (M_local > 0) ? ((size_t)M_local * (size_t)d) : 0;
    const size_t v_total_bytes    = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram    = get_available_ram_bytes();
    const size_t cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && v_total_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] V_local + Vt_R (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, v_total_bytes, cur_per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    double *V_local = (v_elems > 0) ? (double *)aligned_alloc_64(v_elems * sizeof(double)) : NULL;
    double *Vt_R    = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if ((v_elems > 0 && !V_local) || !Vt_R) {
        fprintf(stderr, "[Rank %d] Failed to allocate V_local (%zu bytes)\n", rank, v_elems * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    /* Seeding by col_id ensures all ranks in col_comm start with identical V_local */
    if (v_elems > 0) {
        VSLStreamStatePtr stream;
        vslNewStream(&stream, VSL_BRNG_MT19937, random_state + (unsigned int)col_id * 1337u);
        const size_t max_vsl_chunk = 1ULL << 29;
        for (size_t offset = 0; offset < v_elems; offset += max_vsl_chunk) {
            MKL_INT count = (MKL_INT)((v_elems - offset < max_vsl_chunk) ? (v_elems - offset) : max_vsl_chunk);
            vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, V_local + offset, 0.0, 1.0);
        }
        vslDeleteStream(&stream);
    }

    orthonormalize_v_2d(M_local, d, V_local, Vt_R, row_comm);

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(rank, log_dir, "03b_power_init_V");
    time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

    /* 2D Power Iteration Loop — All NON_TRANSPOSE, beta = 0.0 */
    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "2D Power Iteration");

        /* Step 1a: Local Forward Pass U_partial = X_loc * V_local (N_local x d) */
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM (X * V)");
        if (!has_tile_data || total_nnz == 0) {
            if (N_local > 0 && U_local) {
                memset(U_local, 0, (size_t)N_local * (size_t)d * sizeof(double));
            }
        } else if (!ooc_X) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d, 0.0, U_local, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < N_local; r0 += row_tile_X) {
                MKL_INT r1     = (r0 + row_tile_X < N_local) ? (r0 + row_tile_X) : N_local;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < N_local) {
                    MKL_INT r2         = (r1 + row_tile_X < N_local) ? (r1 + row_tile_X) : N_local;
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
                    b_rows, M_local,
                    (MKL_INT *)(row_ptr_X + r0),
                    (MKL_INT *)(row_ptr_X + r0 + 1),
                    (MKL_INT *)col_ind_X,
                    (double *)values_X
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_X, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d,
                    0.0, U_local + (size_t)r0 * (size_t)d, d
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
        time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

        /* Step 1b: Row AllReduce (sum across P_c column blocks) */
        cpu_timer_init(&timer, "Step 1b: Row AllReduce Forward Pass");
        if (N_local > 0) {
            allreduce_sum_double_chunked(U_local, (size_t)N_local * (size_t)d, row_comm);
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04b_power_forward_row_allreduce", iter, dt);

        /* Step 2a: Local Backward Pass V_partial = X_loc^T * U_local (NON_TRANSPOSE on M_local x N_local Xt) */
        cpu_timer_init(&timer, "Step 2a: Local Backward SpMM (Xt * U)");
        if (!has_tile_data || total_nnz == 0) {
            if (v_elems > 0 && V_local) {
                memset(V_local, 0, v_elems * sizeof(double));
            }
        } else if (!ooc_Xt) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Xt_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, U_local, d, d, 0.0, V_local, d
            );
        } else {
            for (MKL_INT c0 = 0; c0 < M_local; c0 += row_tile_Xt) {
                MKL_INT c1     = (c0 + row_tile_Xt < M_local) ? (c0 + row_tile_Xt) : M_local;
                MKL_INT b_snps = c1 - c0;

#ifdef POSIX_MADV_WILLNEED
                if (c1 < M_local) {
                    MKL_INT c2         = (c1 + row_tile_Xt < M_local) ? (c1 + row_tile_Xt) : M_local;
                    int64_t next_start = (int64_t)row_ptr_Xt[c1];
                    int64_t next_nnz   = (int64_t)row_ptr_Xt[c2] - next_start;
                    if (next_nnz > 0) {
                        advise_mmap_range(col_ind_Xt + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values_Xt + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                sparse_matrix_t tile_Xt;
                mkl_sparse_d_create_csr(
                    &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                    b_snps, N_local,
                    (MKL_INT *)(row_ptr_Xt + c0),
                    (MKL_INT *)(row_ptr_Xt + c0 + 1),
                    (MKL_INT *)col_ind_Xt,
                    (double *)values_Xt
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, U_local, d, d,
                    0.0, V_local + (size_t)c0 * (size_t)d, d
                );
                mkl_sparse_destroy(tile_Xt);

#ifdef POSIX_MADV_DONTNEED
                int64_t cur_start = (int64_t)row_ptr_Xt[c0];
                int64_t cur_nnz   = (int64_t)row_ptr_Xt[c1] - cur_start;
                if (cur_nnz > 0) {
                    advise_mmap_range(col_ind_Xt + cur_start, (size_t)cur_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                    advise_mmap_range(values_Xt + cur_start,  (size_t)cur_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
                }
#endif
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04c_power_backward_spmm", iter, dt);

        /* Step 2b: Column AllReduce (sum across P_r row blocks) */
        cpu_timer_init(&timer, "Step 2b: Col AllReduce Backward Pass");
        if (v_elems > 0) {
            allreduce_sum_double_chunked(V_local, v_elems, col_comm);
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04d_power_backward_col_allreduce", iter, dt);

        /* Step 3: Orthonormalize V_local across row_comm via Distributed Cholesky QR */
        cpu_timer_init(&timer, "Step 3: 2D Cholesky QR");
        orthonormalize_v_2d(M_local, d, V_local, Vt_R, row_comm);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04e_power_cholesky_qr", iter, dt);

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    /* Step 4a: Final Rayleigh-Ritz Projection U_partial = X_loc * V_local (NON_TRANSPOSE) */
    cpu_timer_init(&timer, "Step 4a: Local Rayleigh-Ritz SpMM");
    if (!has_tile_data || total_nnz == 0) {
        if (N_local > 0 && U_local) {
            memset(U_local, 0, (size_t)N_local * (size_t)d * sizeof(double));
        }
    } else if (!ooc_X) {
        mkl_sparse_d_mm(
            SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
            SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d, 0.0, U_local, d
        );
    } else {
        for (MKL_INT r0 = 0; r0 < N_local; r0 += row_tile_X) {
            MKL_INT r1     = (r0 + row_tile_X < N_local) ? (r0 + row_tile_X) : N_local;
            MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
            if (r1 < N_local) {
                MKL_INT r2         = (r1 + row_tile_X < N_local) ? (r1 + row_tile_X) : N_local;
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
                b_rows, M_local,
                (MKL_INT *)(row_ptr_X + r0),
                (MKL_INT *)(row_ptr_X + r0 + 1),
                (MKL_INT *)col_ind_X,
                (double *)values_X
            );
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_X, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d,
                0.0, U_local + (size_t)r0 * (size_t)d, d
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
    time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_spmm", dt);

    /* Step 4b: Row AllReduce Rayleigh-Ritz Pass */
    cpu_timer_init(&timer, "Step 4b: Row AllReduce Rayleigh-Ritz");
    if (N_local > 0) {
        allreduce_sum_double_chunked(U_local, (size_t)N_local * (size_t)d, row_comm);
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04g_power_rayleigh_ritz_row_allreduce", dt);

    if (X_handle)  mkl_sparse_destroy(X_handle);
    if (Xt_handle) mkl_sparse_destroy(Xt_handle);

    /* Evict mmap-backed CSR pages from OS page cache before kNN allocates streaming buffers */
    if (has_tile_data) {
#ifdef POSIX_MADV_DONTNEED
        if (x_is_mmap) {
            advise_mmap_range(row_ptr_X, ((size_t)N_local + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
            if (total_nnz > 0) {
                advise_mmap_range(col_ind_X, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                advise_mmap_range(values_X,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
            }
        }
        if (xt_is_mmap) {
            advise_mmap_range(row_ptr_Xt, ((size_t)M_local + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
            if (total_nnz > 0) {
                advise_mmap_range(col_ind_Xt, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                advise_mmap_range(values_Xt,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
            }
        }
#endif
    }

    mem_tracker_log(rank, log_dir, "04b_power_before_free");
    if (V_local) mkl_free(V_local);
    if (Vt_R)    mkl_free(Vt_R);
}

/**
 * Computes exact K-nearest neighbor indices (stored natively as int32_t) across all global N rows.
 * Because U_local (N_local x d) is replicated across row_comm (size P_c),
 * query rows [N_start, N_end) are sub-partitioned across col_id in [0, P_c)
 * so all P_r * P_c ranks compute disjoint query slices (~N / world_size each)
 * while streaming candidate U slices along col_comm.
 */
void knn_extract_i32_split_nm(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT sub_start_off,
    const MKL_INT sub_end_off, const int d,
    const MKL_INT num_K_nbs, const char *log_dir,
    const double *U_local, int32_t *K_nbs_sub,
    const Grid2D *grid
) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;
    const MKL_INT N_sub   = (sub_end_off > sub_start_off) ? (sub_end_off - sub_start_off) : 0;
    if (N <= 0 || num_K_nbs <= 0) return;

    const MKL_INT actual_k = (num_K_nbs < N) ? num_K_nbs : N;
    CPUTimer timer;
    double   dt = 0.0;

    if (N_sub > 0 && K_nbs_sub) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(K_nbs_sub, (size_t)N_sub * (size_t)num_K_nbs * sizeof(int32_t), POSIX_MADV_SEQUENTIAL);
#endif
    }

    /* Check per-rank node RAM budget before allocating norm buffers */
    cpu_timer_init(&timer, "2D kNN Norms & Allgatherv");
    const int    raw_local_ranks  = get_local_node_ranks();
    const int    local_ranks      = (raw_local_ranks > 0) ? raw_local_ranks : 1;
    const size_t avail_ram        = get_available_ram_bytes();
    const size_t per_rank_ram     = avail_ram / (size_t)local_ranks;
    const size_t norm_alloc_bytes = ((size_t)N + (N_local > 0 ? (size_t)N_local : 0)) * sizeof(double);
    if (avail_ram > 0 && norm_alloc_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] kNN norm buffers (%zu bytes) exceed per-rank available RAM (%zu bytes)\n",
                rank, norm_alloc_bytes, per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    /* 1. Gather global squared row norms across col_comm (size P_r) */
    double *sq_norms       = (double *)aligned_alloc_64((size_t)N * sizeof(double));
    double *sq_norms_local = (N_local > 0) ? (double *)aligned_alloc_64((size_t)N_local * sizeof(double)) : NULL;
    int    *recvcounts     = (int *)malloc((size_t)grid->P_r * sizeof(int));
    int    *displs         = (int *)malloc((size_t)grid->P_r * sizeof(int));

    if (!sq_norms || (N_local > 0 && !sq_norms_local) || !recvcounts || !displs) {
        fprintf(stderr, "[Rank %d] Failed to allocate kNN norm buffers\n", rank);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    if (N_local > 0) {
        #pragma omp parallel for schedule(static)
        for (MKL_INT li = 0; li < N_local; ++li) {
            double norm_sq = 0.0;
            const double *u_row = U_local + (size_t)li * (size_t)d;
            for (int k = 0; k < d; ++k) {
                double val = u_row[k];
                norm_sq += val * val;
            }
            sq_norms_local[li] = norm_sq;
        }
    }

    for (int r = 0; r < grid->P_r; ++r) {
        MKL_INT r_s, r_e;
        get_row_range_4aligned(N, r, grid->P_r, &r_s, &r_e);
        recvcounts[r] = (int)(r_e - r_s);
        displs[r]     = (int)r_s;
    }

    MPI_Allgatherv(
        sq_norms_local, (int)N_local, MPI_DOUBLE,
        sq_norms, recvcounts, displs, MPI_DOUBLE,
        grid->col_comm
    );

    if (sq_norms_local) mkl_free(sq_norms_local);
    free(recvcounts);
    free(displs);
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05a_knn_norms_allgatherv", dt);

    /* 2. Size query-row tile (B_TILE) and source-row tile (SRC_TILE) to per-rank RAM budget */
    cpu_timer_init(&timer, "2D kNN Buffer Alloc");
    const size_t cur_avail_ram   = get_available_ram_bytes();
    const size_t per_rank_budget = (cur_avail_ram / (size_t)local_ranks) / 4;

    MKL_INT src_tile = (MKL_INT)(per_rank_budget / (2 * ((size_t)256 * sizeof(double) + (size_t)d * sizeof(double))));
    if (src_tile < 256)   src_tile = 256;
    if (src_tile > 32768) src_tile = 32768;
    if (src_tile > N)     src_tile = N;

    size_t  dist_row_bytes = (size_t)src_tile * sizeof(double);
    MKL_INT max_b_tile     = (MKL_INT)((per_rank_budget / 2) / (dist_row_bytes > 0 ? dist_row_bytes : 1));
    if (max_b_tile < 1)   max_b_tile = 1;
    if (max_b_tile > 256) max_b_tile = 256;

    const MKL_INT B_TILE = (N_sub > 0 && N_sub < max_b_tile) ? N_sub : max_b_tile;

    const size_t stream_alloc_bytes =
        (size_t)src_tile * (size_t)d * sizeof(double) +
        (N_sub > 0
            ? ((size_t)N_sub * (size_t)actual_k * sizeof(DistPair) +
               (size_t)N_sub * sizeof(MKL_INT) +
               (size_t)B_TILE * (size_t)src_tile * sizeof(double))
            : 0);
    const size_t cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && stream_alloc_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] kNN streaming buffers (%zu bytes) exceed per-rank available RAM (%zu bytes)\n",
                rank, stream_alloc_bytes, cur_per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    DistPair *all_heaps  = NULL;
    MKL_INT  *heap_sizes = NULL;
    double   *Dist_block = NULL;
    double   *U_recv_buf = (double *)aligned_alloc_64((size_t)src_tile * (size_t)d * sizeof(double));
    if (!U_recv_buf) {
        fprintf(stderr, "[Rank %d] Failed to allocate kNN U_recv_buf (%zu bytes)\n",
                rank, (size_t)src_tile * (size_t)d * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    if (N_sub > 0) {
        all_heaps  = (DistPair *)aligned_alloc_64((size_t)N_sub * (size_t)actual_k * sizeof(DistPair));
        heap_sizes = (MKL_INT *)calloc((size_t)N_sub, sizeof(MKL_INT));
        Dist_block = (double *)aligned_alloc_64((size_t)B_TILE * (size_t)src_tile * sizeof(double));
        if (!all_heaps || !heap_sizes || !Dist_block) {
            fprintf(stderr, "[Rank %d] Failed to allocate kNN streaming buffers\n", rank);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }
    dt = cpu_timer_destroy(&timer);

    mem_tracker_log(rank, log_dir, "05_knn_buffers_allocated");
    time_tracker_log(rank, log_dir, "05b_knn_buffer_alloc", dt);

    const double *U_query_sub = (N_sub > 0) ? (U_local + (size_t)sub_start_off * (size_t)d) : NULL;

    double bcast_sec       = 0.0;
    double dgemm_sec       = 0.0;
    double heap_update_sec = 0.0;

    /* 3. Stream candidate U slices along col_comm (across all P_r row groups) */
    for (int src_row = 0; src_row < grid->P_r; ++src_row) {
        MKL_INT src_start, src_end;
        get_row_range_4aligned(N, src_row, grid->P_r, &src_start, &src_end);
        const MKL_INT N_src = src_end - src_start;
        if (N_src <= 0) continue;

        for (MKL_INT c_offset = 0; c_offset < N_src; c_offset += src_tile) {
            const MKL_INT C_curr = (src_tile < N_src - c_offset) ? src_tile : (N_src - c_offset);
            const double *U_src_ptr = (grid->row_id == src_row)
                ? (U_local + (size_t)c_offset * (size_t)d)
                : U_recv_buf;

            const double t_bcast0 = MPI_Wtime();
            MPI_Bcast((void *)U_src_ptr, (int)(C_curr * d), MPI_DOUBLE, src_row, grid->col_comm);
            bcast_sec += (MPI_Wtime() - t_bcast0);

            if (N_sub <= 0) continue;

            for (MKL_INT sub_block_start = 0; sub_block_start < N_sub; sub_block_start += B_TILE) {
                const MKL_INT B_curr = (B_TILE < N_sub - sub_block_start)
                    ? B_TILE
                    : (N_sub - sub_block_start);
                const double *U_query_block = U_query_sub + (size_t)sub_block_start * (size_t)d;

                const double t_gemm0 = MPI_Wtime();
                cblas_dgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    B_curr, C_curr, d,
                    1.0, U_query_block, d,
                    U_src_ptr, d,
                    0.0, Dist_block, C_curr
                );
                dgemm_sec += (MPI_Wtime() - t_gemm0);

                const double t_heap0 = MPI_Wtime();
                #pragma omp parallel for schedule(dynamic)
                for (MKL_INT r = 0; r < B_curr; ++r) {
                    const MKL_INT sub_i     = sub_block_start + r;
                    const MKL_INT global_i  = N_start + sub_start_off + sub_i;
                    const double  sq_norm_i = sq_norms[global_i];

                    const double *G_row = Dist_block + (size_t)r * (size_t)C_curr;
                    DistPair     *heap  = all_heaps + (size_t)sub_i * (size_t)actual_k;
                    MKL_INT       h_sz  = heap_sizes[sub_i];

                    for (MKL_INT c = 0; c < C_curr; ++c) {
                        const MKL_INT global_j = src_start + c_offset + c;
                        double d_sq = (global_j == global_i)
                            ? 0.0
                            : (sq_norm_i + sq_norms[global_j] - 2.0 * G_row[c]);
                        if (d_sq < 0.0) d_sq = 0.0;

                        if (h_sz < actual_k) {
                            heap[h_sz].dist_sq = d_sq;
                            heap[h_sz].index   = global_j;
                            heapify_up(heap, h_sz);
                            h_sz++;
                        } else if (d_sq < heap[0].dist_sq) {
                            heap[0].dist_sq = d_sq;
                            heap[0].index   = global_j;
                            heapify_down(heap, actual_k, 0);
                        }
                    }
                    heap_sizes[sub_i] = h_sz;
                }
                heap_update_sec += (MPI_Wtime() - t_heap0);
            }
        }
    }

    time_tracker_log(rank, log_dir, "05c_knn_bcast_comm", bcast_sec);
    time_tracker_log(rank, log_dir, "05d_knn_dgemm_comp", dgemm_sec);
    time_tracker_log(rank, log_dir, "05e_knn_heap_update", heap_update_sec);

    /* 4. Extract sorted int32_t neighbor indices into K_nbs_sub */
    cpu_timer_init(&timer, "2D kNN Heap Extract");
    if (N_sub > 0 && K_nbs_sub) {
        #pragma omp parallel for schedule(static)
        for (MKL_INT sub_i = 0; sub_i < N_sub; ++sub_i) {
            DistPair *heap    = all_heaps + (size_t)sub_i * (size_t)actual_k;
            int32_t  *out_row = K_nbs_sub + (size_t)sub_i * (size_t)num_K_nbs;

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

#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(
            K_nbs_sub,
            (size_t)N_sub * (size_t)num_K_nbs * sizeof(int32_t),
            POSIX_MADV_DONTNEED
        );
#endif
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05f_knn_heap_extract", dt);

    mem_tracker_log(rank, log_dir, "06_knn_before_free");

    if (U_recv_buf) mkl_free(U_recv_buf);
    if (Dist_block) mkl_free(Dist_block);
    if (all_heaps)  mkl_free(all_heaps);
    free(heap_sizes);
    mkl_free(sq_norms);
}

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
) {
    CPUTimer timer;
    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;
    const MKL_INT N_sub   = (sub_end_off > sub_start_off) ? (sub_end_off - sub_start_off) : 0;

    cpu_timer_init(&timer, "Alloc D_local");
    const size_t d_local_bytes = (N_local > 0) ? ((size_t)N_local * (size_t)d * sizeof(double)) : 0;
    if (d_local_bytes > 0) {
        const int    raw_local_ranks = get_local_node_ranks();
        const int    local_ranks     = (raw_local_ranks > 0) ? raw_local_ranks : 1;
        const size_t avail_ram       = get_available_ram_bytes();
        const size_t per_rank_ram    = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && d_local_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] D_local (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, d_local_bytes, per_rank_ram);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    double *D_local = (d_local_bytes > 0) ? (double *)aligned_alloc_64(d_local_bytes) : NULL;
    if (d_local_bytes > 0 && !D_local) {
        fprintf(stderr, "[Rank %d] Failed to allocate D_local (%zu bytes)\n", rank, d_local_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    const double alloc_dt = cpu_timer_destroy(&timer);

    mem_tracker_log(rank, log_dir, "03a_calc_D_local_alloc");
    time_tracker_log(rank, log_dir, "03a_calc_D_local_alloc", alloc_dt);

    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_dual_csr_split_nm(
        N_local, M_local, d, n_iter,
        row_ptr_X, col_ind_X, values_X, x_is_mmap,
        row_ptr_Xt, col_ind_Xt, values_Xt, xt_is_mmap,
        log_dir, D_local, grid->col_id,
        grid->row_comm, grid->col_comm, seed
    );
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04_block_power_total", *block_power_time);

    if (rank == 0) {
        printf("2D Block Power Iteration completed in: %.4f seconds\n\n", *block_power_time);
    }

    cpu_timer_init(&timer, "KNN");
    knn_extract_i32_split_nm(
        N, N_start, N_end, sub_start_off, sub_end_off,
        d, num_K_nbs, log_dir, D_local, K_nb_sub, grid
    );
    *knn_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05_knn_total", *knn_time);

    if (rank == 0) {
        printf("2D Distance matrix computation completed in: %.4f seconds\n\n", *knn_time);
        if (K_nb_sub && N_sub >= 5 && num_K_nbs >= 5) {
            printf("Top 5x5 Submatrix of K neighbor indices:\n");
            for (int i = 0; i < 5; ++i) {
                printf("Row %d: [", i);
                for (int j = 0; j < 5; ++j) {
                    printf("%d%s", K_nb_sub[(size_t)i * (size_t)num_K_nbs + j], (j == 4) ? "" : ", ");
                }
                printf("]\n");
            }
        }
    }

    if (D_local) mkl_free(D_local);
}

int save_dist_mat_bin_i32_split_nm(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT global_sub_start,
    const MKL_INT N_sub, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const int32_t *K_nb_sub,
    const int rank, double *save_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Save KNN indices");

    const size_t header_size = 5 * sizeof(int32_t); /* 20 bytes */

    /* 1. Rank 0 creates/truncates file and writes 20-byte binary header */
    cpu_timer_init(&step_timer, "Save Header Barrier");
    if (rank == 0) {
        int fd = open(file_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            perror("Rank 0 failed to create binary output file");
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

        if (write(fd, header_buf, header_size) != (ssize_t)header_size) {
            perror("Error writing header");
            close(fd);
            return 1;
        }
        close(fd);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "08a_save_header_barrier", step_dt);

    /* 2. Each rank writes its disjoint [global_sub_start, global_sub_start + N_sub) slice directly */
    cpu_timer_init(&step_timer, "Save Direct pwrite");
    const size_t total_elements = (N_sub > 0) ? ((size_t)N_sub * (size_t)num_K_nbs) : 0;
    if (total_elements > 0) {
        const size_t total_bytes = total_elements * sizeof(int32_t);

        int fd = open(file_path, O_WRONLY);
        if (fd < 0) {
            fprintf(stderr, "Rank %d failed opening file for pwrite\n", rank);
            return 1;
        }

        off_t       target_offset = (off_t)header_size + ((off_t)global_sub_start * (off_t)num_K_nbs * (off_t)sizeof(int32_t));
        size_t      bytes_written = 0;
        const char *byte_ptr      = (const char *)K_nb_sub;

        while (bytes_written < total_bytes) {
            ssize_t ret = pwrite(
                fd, byte_ptr + bytes_written,
                total_bytes - bytes_written,
                target_offset + (off_t)bytes_written
            );
            if (ret <= 0) {
                fprintf(stderr, "Rank %d error writing payload at offset %lld\n", rank, (long long)target_offset);
                close(fd);
                return 1;
            }
            bytes_written += (size_t)ret;
        }

        close(fd);
        mem_tracker_log(rank, log_dir, "08_save_bin_direct_int32");
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "08b_save_convert_pwrite", step_dt);

    if (rank == 0) {
        printf("Successfully saved distributed K-nearest neighbor indices (int32_t) to %s\n", file_path);
    }

    *save_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "08_save_bin_total", *save_time);
    return 0;
}
