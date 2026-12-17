#define _XOPEN_SOURCE 700

#include <fcntl.h>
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
 * Block Power Iteration (Subspace Iteration) for Sparse Matrix X^T (M_local x N) in CSR format.
 * Compatible with read-only (PROT_READ) and out-of-core mmap-backed CSR arrays.
 */
void block_power_iter_split_m_tp(
    const MKL_INT N, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U,
    unsigned int random_state
) {
    if (N <= 0 || d <= 0) return;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    // Handle empty column partitions cleanly without breaking MPI collectives
    if (M_local <= 0 || !row_ptr) {
        cpu_timer_init(&timer, "Power Init V (empty)");
        double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
        if (!Vt_R) {
            fprintf(stderr, "[Rank %d] Failed to allocate Vt_R (%zu bytes)\n",
                    rank, (size_t)d * (size_t)d * sizeof(double));
            MPI_Abort(MPI_COMM_WORLD, -1);
        }

        orthonormalize_distributed_v(0, d, NULL, Vt_R);
        dt = cpu_timer_destroy(&timer);
        mem_tracker_log(rank, log_dir, "03b_power_init_V");
        time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

        for (int iter = 0; iter < n_iter; ++iter) {
            cpu_timer_init(&iter_timer, "Power Iteration (empty)");

            cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
            memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

            cpu_timer_init(&timer, "Step 1b: AllReduce Forward Pass");
            MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(rank, log_dir, "04b_power_forward_allreduce", iter, dt);

            time_tracker_log_iter(rank, log_dir, "04c_power_backward_spmm", iter, 0.0);

            cpu_timer_init(&timer, "Step 3 & 4: Distributed Cholesky QR");
            orthonormalize_distributed_v(0, d, NULL, Vt_R);
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(rank, log_dir, "04d_power_cholesky_qr", iter, dt);

            const double iter_dt = cpu_timer_destroy(&iter_timer);
            mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
            time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
        }

        cpu_timer_init(&timer, "Step 5a: Local Rayleigh-Ritz SpMM");
        memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
        dt = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "04e_power_rayleigh_ritz_spmm", dt);

        cpu_timer_init(&timer, "Step 5b: AllReduce Rayleigh-Ritz Pass");
        MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_allreduce", dt);

        mem_tracker_log(rank, log_dir, "04b_power_before_free");
        mkl_free(Vt_R);
        return;
    }

    cpu_timer_init(&timer, "Power Init V");

    const int64_t base_idx  = (int64_t)row_ptr[0];
    const int64_t total_nnz = (int64_t)row_ptr[M_local] - base_idx;
    const size_t  csr_bytes = ((size_t)M_local + 1) * sizeof(MKL_INT) +
                              (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));

    // Advise OS page cache for sequential streaming over mmap-backed CSR arrays
#ifdef POSIX_MADV_SEQUENTIAL
    advise_mmap_range(row_ptr, ((size_t)M_local + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
    if (total_nnz > 0) {
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_SEQUENTIAL);
    }
#endif

    // Switch to row-tiled zero-copy CSR streaming if local CSR exceeds per-rank RAM budget
    const int     local_ranks = get_local_node_ranks();
    const size_t  avail_ram   = get_available_ram_bytes();
    const size_t  ram_budget  = (avail_ram / (size_t)local_ranks) / 2;
    const bool    out_of_core = (avail_ram > 0) && (csr_bytes > ram_budget);
    const MKL_INT row_tile    = out_of_core ? ((M_local < 32768) ? M_local : 32768) : M_local;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    // Single MKL handle for X^T (M_local x N) when CSR fits in page cache
    sparse_matrix_t Xt_handle = NULL;
    if (!out_of_core) {
#ifdef POSIX_MADV_WILLNEED
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
        }
#endif
        mkl_sparse_d_create_csr(
            &Xt_handle,
            SPARSE_INDEX_BASE_ZERO,
            M_local, N,
            (MKL_INT *)row_ptr,
            (MKL_INT *)(row_ptr + 1),
            (MKL_INT *)col_ind,
            (double *)values
        );
    }

    // Check per-rank node RAM budget before allocating V (M_local x d) and Vt_R (d x d)
    const size_t v_elems       = (size_t)M_local * (size_t)d;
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

    // Initialize V with independent Gaussian noise per rank (chunked for 32-bit VSL count)
    VSLStreamStatePtr stream;
    vslNewStream(&stream, VSL_BRNG_MT19937, random_state + (unsigned int)rank * 1337u);
    const size_t max_vsl_chunk = 1ULL << 29;
    for (size_t offset = 0; offset < v_elems; offset += max_vsl_chunk) {
        MKL_INT count = (MKL_INT)((v_elems - offset < max_vsl_chunk) ? (v_elems - offset) : max_vsl_chunk);
        vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, V + offset, 0.0, 1.0);
    }
    vslDeleteStream(&stream);

    orthonormalize_distributed_v(M_local, d, V, Vt_R);

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(rank, log_dir, "03b_power_init_V");
    time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "Power Iteration");

        // Step 1a: Forward pass U = (X^T)^T @ V (N x d)
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
        } else {
            for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
                MKL_INT r1     = (r0 + row_tile < M_local) ? (r0 + row_tile) : M_local;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M_local) {
                    MKL_INT r2         = (r1 + row_tile < M_local) ? (r1 + row_tile) : M_local;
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
                    b_rows, N,
                    (MKL_INT *)(row_ptr + r0),
                    (MKL_INT *)(row_ptr + r0 + 1),
                    (MKL_INT *)col_ind,
                    (double *)values
                );
                double beta = (r0 == 0) ? 0.0 : 1.0;
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V + (size_t)r0 * (size_t)d, d, d,
                    beta, U, d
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
        time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

        // Step 1b: AllReduce Forward Pass (U = sum(U_local))
        cpu_timer_init(&timer, "Step 1b: AllReduce Forward Pass");
        MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04b_power_forward_allreduce", iter, dt);

        // Step 2: Backward pass V = X^T @ U (M_local x d)
        cpu_timer_init(&timer, "Step 2: Local Backward SpMM");
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Xt_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, U, d, d, 0.0, V, d);
        } else {
            for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
                MKL_INT r1     = (r0 + row_tile < M_local) ? (r0 + row_tile) : M_local;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M_local) {
                    MKL_INT r2         = (r1 + row_tile < M_local) ? (r1 + row_tile) : M_local;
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
                    b_rows, N,
                    (MKL_INT *)(row_ptr + r0),
                    (MKL_INT *)(row_ptr + r0 + 1),
                    (MKL_INT *)col_ind,
                    (double *)values
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, U, d, d,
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
        time_tracker_log_iter(rank, log_dir, "04c_power_backward_spmm", iter, dt);

        // Step 3 & 4: Orthonormalize V in-place via distributed Cholesky QR
        cpu_timer_init(&timer, "Step 3 & 4: Distributed Cholesky QR");
        orthonormalize_distributed_v(M_local, d, V, Vt_R);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04d_power_cholesky_qr", iter, dt);

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    // Step 5a: Final Rayleigh-Ritz projection U = (X^T)^T @ V
    cpu_timer_init(&timer, "Step 5a: Local Rayleigh-Ritz SpMM");
    if (!out_of_core) {
        mkl_sparse_d_mm(SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
    } else {
        for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
            MKL_INT r1     = (r0 + row_tile < M_local) ? (r0 + row_tile) : M_local;
            MKL_INT b_rows = r1 - r0;

            sparse_matrix_t tile_Xt;
            mkl_sparse_d_create_csr(
                &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                b_rows, N,
                (MKL_INT *)(row_ptr + r0),
                (MKL_INT *)(row_ptr + r0 + 1),
                (MKL_INT *)col_ind,
                (double *)values
            );
            double beta = (r0 == 0) ? 0.0 : 1.0;
            mkl_sparse_d_mm(
                SPARSE_OPERATION_TRANSPOSE, 1.0, tile_Xt, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V + (size_t)r0 * (size_t)d, d, d,
                beta, U, d
            );
            mkl_sparse_destroy(tile_Xt);
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04e_power_rayleigh_ritz_spmm", dt);

    // Step 5b: AllReduce Rayleigh-Ritz Pass
    cpu_timer_init(&timer, "Step 5b: AllReduce Rayleigh-Ritz Pass");
    MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_allreduce", dt);

    if (Xt_handle) {
        mkl_sparse_destroy(Xt_handle);
    }

#ifdef POSIX_MADV_DONTNEED
    advise_mmap_range(row_ptr, ((size_t)M_local + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
    if (total_nnz > 0) {
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
    }
#endif

    mem_tracker_log(rank, log_dir, "04b_power_before_free");
    mkl_free(V);
    mkl_free(Vt_R);
}


void calculate_split_m_tp(
    const MKL_INT N, const MKL_INT M_local,
    const MKL_INT M_global, const int rank,
    const int world_size, const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, MKL_INT *K_nb,
    double *block_power_time, double *knn_time,
    const unsigned int seed
) {
    CPUTimer timer;

    printf("Running rank=%d/%d with M_local=%lld/%lld\n", rank, world_size, (long long)M_local, (long long)M_global);

    // Check per-rank node RAM budget before allocating replicated D_final (N x d)
    cpu_timer_init(&timer, "Alloc D_final");
    const size_t d_final_bytes = (size_t)N * (size_t)d * sizeof(double);
    if (d_final_bytes > 0) {
        const int    local_ranks  = get_local_node_ranks();
        const size_t avail_ram    = get_available_ram_bytes();
        const size_t per_rank_ram = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && d_final_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] D_final (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, d_final_bytes, per_rank_ram);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    // Allocate output matrix D_final (N x d) on 64-byte aligned heap
    double *D_final = (d_final_bytes > 0) ? (double *)aligned_alloc_64(d_final_bytes) : NULL;
    if (d_final_bytes > 0 && !D_final) {
        fprintf(stderr, "[Rank %d] Failed to allocate D_final (%zu bytes)\n", rank, d_final_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    const double alloc_dt = cpu_timer_destroy(&timer);

    mem_tracker_log(rank, log_dir, "03a_calc_D_final_alloc");
    time_tracker_log(rank, log_dir, "03b_calc_D_final_alloc", alloc_dt);

    // 2. Execute Block Power Iteration
    printf("=== Running Block Power Iteration (%d iterations, d=%d) of rank=%d ===\n", n_iter, d, rank);

    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_split_m_tp(
        N, M_local, d, n_iter, row_ptr, col_ind,
        values, log_dir, D_final, seed
    );
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04_block_power_total", *block_power_time);

    printf("Block Power Iteration rank=%d completed in: %.4f seconds\n\n", rank, *block_power_time);

    // 3. Compute N x N Distance Matrix
    printf("=== Computing Pairwise Distance Matrix (%lld x %lld) of rank=%d ===\n", (long long)N, (long long)N, rank);

    cpu_timer_init(&timer, "KNN");
    MKL_INT N_start = 0, N_end = 0;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    knn_extract_split_m(N, N_start, N_end, d, num_K_nbs, log_dir, D_final, K_nb);
    *knn_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05_knn_total", *knn_time);

    printf("Distance matrix computation of rank %d completed in: %.4f seconds\n\n", rank, *knn_time);

    if (rank == 0 && K_nb && (N_end - N_start) >= 5 && num_K_nbs >= 5) {
        printf("Top 5x5 Submatrix of K neighbor indices:\n");
        for (int i = 0; i < 5; ++i) {
            printf("Row %d: [", i);
            for (int j = 0; j < 5; ++j) {
                printf("%lld%s", (long long)K_nb[(size_t)i * (size_t)num_K_nbs + j], (j == 4) ? "" : ", ");
            }
            printf("]\n");
        }
    }

    if (D_final) mkl_free(D_final);
}
