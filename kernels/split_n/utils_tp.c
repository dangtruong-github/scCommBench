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
 * Block Power Iteration (Subspace Iteration) for Row-Partitioned Sparse Matrix
 * stored transposed as X_local^T (M x N_local) in CSR format.
 * U_local has shape (N_local x d).
 * Compatible with read-only (PROT_READ) and out-of-core mmap-backed CSR arrays.
 */
void block_power_iter_split_n_tp(
    const MKL_INT N_local, const MKL_INT M, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U_local,
    unsigned int random_state
) {
    if (M <= 0 || d <= 0) return;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const bool has_local_rows = (N_local > 0 && row_ptr != NULL);

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init V");

    const int64_t base_idx  = has_local_rows ? (int64_t)row_ptr[0] : 0;
    const int64_t total_nnz = has_local_rows ? ((int64_t)row_ptr[M] - base_idx) : 0;
    const size_t  csr_bytes = has_local_rows
        ? (((size_t)M + 1) * sizeof(MKL_INT) +
           (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double)))
        : 0;

    if (has_local_rows) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(row_ptr, ((size_t)M + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_SEQUENTIAL);
        }
#endif
    }

    // Switch to row-tiled zero-copy CSR streaming over X_local^T rows if CSR exceeds per-rank RAM budget
    const int     local_ranks = get_local_node_ranks();
    const size_t  avail_ram   = get_available_ram_bytes();
    const size_t  ram_budget  = (avail_ram / (size_t)local_ranks) / 2;
    const bool    out_of_core = has_local_rows && (csr_bytes > ram_budget);
    const MKL_INT row_tile    = out_of_core ? ((M < 32768) ? M : 32768) : M;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    // Single MKL handle for X_local^T (M x N_local) when CSR fits in page cache
    sparse_matrix_t Xt_handle = NULL;
    if (has_local_rows && !out_of_core) {
#ifdef POSIX_MADV_WILLNEED
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
        }
#endif
        mkl_sparse_d_create_csr(
            &Xt_handle,
            SPARSE_INDEX_BASE_ZERO,
            M, N_local,
            (MKL_INT *)row_ptr,
            (MKL_INT *)(row_ptr + 1),
            (MKL_INT *)col_ind,
            (double *)values
        );
    }

    // Check per-rank node RAM budget before allocating replicated V (M x d) and Vt_R (d x d)
    const size_t v_elems       = (size_t)M * (size_t)d;
    const size_t v_total_bytes = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram = get_available_ram_bytes();
    const size_t per_rank_ram  = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && v_total_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] V + Vt_R (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, v_total_bytes, per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    double *V    = (double *)aligned_alloc_64(v_elems * sizeof(double));
    double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if (!V || !Vt_R) {
        fprintf(stderr, "[Rank %d] Failed to allocate V (%zu bytes)\n", rank, v_elems * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // Identical seed across ranks yields identical initial orthonormal V without MPI communication
    VSLStreamStatePtr stream;
    vslNewStream(&stream, VSL_BRNG_MT19937, random_state);
    const size_t max_vsl_chunk = 1ULL << 29;
    for (size_t offset = 0; offset < v_elems; offset += max_vsl_chunk) {
        MKL_INT count = (MKL_INT)((v_elems - offset < max_vsl_chunk) ? (v_elems - offset) : max_vsl_chunk);
        vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, V + offset, 0.0, 1.0);
    }
    vslDeleteStream(&stream);

    orthonormalize_local_v(M, d, V, Vt_R);

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(rank, log_dir, "03b_power_init_V");
    time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "Power Iteration");

        // Step 1: Local Forward Pass U_local = (X_local^T)^T @ V (N_local x d, zero MPI)
        cpu_timer_init(&timer, "Step 1: Local Forward SpMM");
        if (has_local_rows) {
            if (!out_of_core) {
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U_local, d
                );
            } else {
                for (MKL_INT r0 = 0; r0 < M; r0 += row_tile) {
                    MKL_INT b_rows = (M - r0 < row_tile) ? (M - r0) : row_tile;
                    MKL_INT r1     = r0 + b_rows;

#ifdef POSIX_MADV_WILLNEED
                    if (r1 < M) {
                        MKL_INT next_rows  = (M - r1 < row_tile) ? (M - r1) : row_tile;
                        MKL_INT r2         = r1 + next_rows;
                        int64_t next_start = (int64_t)row_ptr[r1];
                        int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                        if (next_nnz > 0) {
                            advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                            advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                        }
                    }
#endif
                    sparse_matrix_t tile_Xt;
                    mkl_sparse_d_create_csr(
                        &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                        b_rows, N_local,
                        (MKL_INT *)(row_ptr + r0),
                        (MKL_INT *)(row_ptr + r0 + 1),
                        (MKL_INT *)col_ind,
                        (double *)values
                    );
                    double beta = (r0 == 0) ? 0.0 : 1.0;
                    mkl_sparse_d_mm(
                        SPARSE_OPERATION_TRANSPOSE, 1.0, tile_Xt, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, V + (size_t)r0 * (size_t)d, d, d,
                        beta, U_local, d
                    );
                    mkl_sparse_destroy(tile_Xt);

#ifdef POSIX_MADV_DONTNEED
                    int64_t cur_start = (int64_t)row_ptr[r0];
                    int64_t cur_nnz   = (int64_t)row_ptr[r1] - cur_start;
                    if (cur_nnz > 0) {
                        advise_mmap_range(col_ind + cur_start, (size_t)cur_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                        advise_mmap_range(values + cur_start,  (size_t)cur_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
                    }
#endif
                }
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

        // Step 2a: Local Backward Pass V_partial = X_local^T @ U_local (M x d)
        cpu_timer_init(&timer, "Step 2a: Local Backward SpMM");
        if (!has_local_rows) {
            memset(V, 0, v_elems * sizeof(double));
        } else if (!out_of_core) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Xt_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, U_local, d, d, 0.0, V, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < M; r0 += row_tile) {
                MKL_INT b_rows = (M - r0 < row_tile) ? (M - r0) : row_tile;
                MKL_INT r1     = r0 + b_rows;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M) {
                    MKL_INT next_rows  = (M - r1 < row_tile) ? (M - r1) : row_tile;
                    MKL_INT r2         = r1 + next_rows;
                    int64_t next_start = (int64_t)row_ptr[r1];
                    int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                    if (next_nnz > 0) {
                        advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                sparse_matrix_t tile_Xt;
                mkl_sparse_d_create_csr(
                    &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                    b_rows, N_local,
                    (MKL_INT *)(row_ptr + r0),
                    (MKL_INT *)(row_ptr + r0 + 1),
                    (MKL_INT *)col_ind,
                    (double *)values
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, U_local, d, d,
                    0.0, V + (size_t)r0 * (size_t)d, d
                );
                mkl_sparse_destroy(tile_Xt);

#ifdef POSIX_MADV_DONTNEED
                int64_t cur_start = (int64_t)row_ptr[r0];
                int64_t cur_nnz   = (int64_t)row_ptr[r1] - cur_start;
                if (cur_nnz > 0) {
                    advise_mmap_range(col_ind + cur_start, (size_t)cur_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
                    advise_mmap_range(values + cur_start,  (size_t)cur_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
                }
#endif
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04b_power_backward_spmm", iter, dt);

        // Step 2b: Global AllReduce over V (M x d, chunked for 32-bit MPI count)
        cpu_timer_init(&timer, "Step 2b: AllReduce Backward Pass");
        const size_t max_mpi_chunk = (size_t)INT_MAX;
        for (size_t offset = 0; offset < v_elems; offset += max_mpi_chunk) {
            int count = (int)((v_elems - offset < max_mpi_chunk) ? (v_elems - offset) : max_mpi_chunk);
            MPI_Allreduce(MPI_IN_PLACE, V + offset, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04c_power_allreduce", iter, dt);

        // Step 3: Local Cholesky QR Orthonormalization of V (zero MPI)
        cpu_timer_init(&timer, "Step 3: Local Cholesky QR");
        orthonormalize_local_v(M, d, V, Vt_R);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04d_power_cholesky_qr", iter, dt);

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    // Step 4: Final Local Rayleigh-Ritz Projection U_local = (X_local^T)^T @ V (zero MPI)
    cpu_timer_init(&timer, "Step 4: Local Rayleigh-Ritz SpMM");
    if (has_local_rows) {
        if (!out_of_core) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U_local, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < M; r0 += row_tile) {
                MKL_INT b_rows = (M - r0 < row_tile) ? (M - r0) : row_tile;

                sparse_matrix_t tile_Xt;
                mkl_sparse_d_create_csr(
                    &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                    b_rows, N_local,
                    (MKL_INT *)(row_ptr + r0),
                    (MKL_INT *)(row_ptr + r0 + 1),
                    (MKL_INT *)col_ind,
                    (double *)values
                );
                double beta = (r0 == 0) ? 0.0 : 1.0;
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V + (size_t)r0 * (size_t)d, d, d,
                    beta, U_local, d
                );
                mkl_sparse_destroy(tile_Xt);
            }
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04e_power_rayleigh_ritz", dt);

    if (Xt_handle) {
        mkl_sparse_destroy(Xt_handle);
    }

    if (has_local_rows) {
#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(row_ptr, ((size_t)M + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
        }
#endif
    }

    mem_tracker_log(rank, log_dir, "04b_power_before_free");
    mkl_free(V);
    mkl_free(Vt_R);
}

void calculate_split_n_tp(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT M_global,
    const int rank, const int world_size,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, MKL_INT *K_nb,
    double *block_power_time, double *knn_time,
    const unsigned int seed
) {
    CPUTimer timer;
    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;

    printf("Running rank=%d/%d with N_local=%lld/%lld (rows [%lld, %lld))\n",
           rank, world_size, (long long)N_local, (long long)N,
           (long long)N_start, (long long)N_end);

    // Allocate local embedding slice D_local (N_local x d) instead of full (N x d)
    cpu_timer_init(&timer, "Alloc D_local");
    const size_t d_local_bytes = (size_t)N_local * (size_t)d * sizeof(double);
    double *D_local = (d_local_bytes > 0) ? (double *)aligned_alloc_64(d_local_bytes) : NULL;
    if (d_local_bytes > 0 && !D_local) {
        fprintf(stderr, "[Rank %d] Failed to allocate D_local (%zu bytes)\n", rank, d_local_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    const double alloc_dt = cpu_timer_destroy(&timer);

    mem_tracker_log(rank, log_dir, "03a_calc_D_local_alloc");
    time_tracker_log(rank, log_dir, "03a_calc_D_local_alloc", alloc_dt);

    // 2. Execute Row-Partitioned Block Power Iteration
    printf("=== Running Row-Split Block Power Iteration (%d iterations, d=%d) of rank=%d ===\n",
           n_iter, d, rank);

    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_split_n_tp(
        N_local, M_global, d, n_iter, row_ptr,
        col_ind, values, log_dir, D_local, seed
    );
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04_block_power_total", *block_power_time);

    printf("Block Power Iteration rank=%d completed in: %.4f seconds\n\n", rank, *block_power_time);

    // 3. Compute Exact K-Nearest Neighbors across Global N
    printf("=== Computing Pairwise Distance Matrix (%lld x %lld) of rank=%d ===\n",
           (long long)N_local, (long long)N, rank);

    cpu_timer_init(&timer, "KNN");
    knn_extract_split_n(N, N_start, N_end, d, num_K_nbs, log_dir, D_local, K_nb);
    *knn_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05_knn_total", *knn_time);

    printf("Distance matrix computation of rank %d completed in: %.4f seconds\n\n", rank, *knn_time);

    if (rank == 0 && K_nb && N_local >= 5 && num_K_nbs >= 5) {
        printf("Top 5x5 Submatrix of K neighbor indices:\n");
        for (int i = 0; i < 5; ++i) {
            printf("Row %d: [", i);
            for (int j = 0; j < 5; ++j) {
                printf("%lld%s", (long long)K_nb[(size_t)i * (size_t)num_K_nbs + j], (j == 4) ? "" : ", ");
            }
            printf("]\n");
        }
    }

    if (D_local) mkl_free(D_local);
}
