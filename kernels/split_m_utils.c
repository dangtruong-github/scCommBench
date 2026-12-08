#define _XOPEN_SOURCE 700

#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>

#include "kernels.h"
#include "split_m_utils.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

/**
 * Queries the number of MPI ranks sharing the local physical node.
 */
static int get_local_node_ranks(void) {
    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node_comm);
    int local_ranks = 1;
    MPI_Comm_size(node_comm, &local_ranks);
    MPI_Comm_free(&node_comm);

    return (local_ranks > 0) ? local_ranks : 1;
}

/**
 * Globally orthonormalizes column-partitioned V (M_local x d, Row-Major)
 * across all MPI ranks via distributed Cholesky QR:
 *   G = sum_rank(V_local^T * V_local) = R^T * R,  V_local <- V_local * R^{-1}
 */
static void orthonormalize_distributed_v(
    const MKL_INT M_local, const int d,
    double *V, double *Vt_R
) {
    if (M_local > 0) {
        cblas_dgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans,
            d, d, M_local, 1.0, V, d, V, d, 0.0, Vt_R, d
        );
    } else {
        memset(Vt_R, 0, (size_t)d * (size_t)d * sizeof(double));
    }

    MPI_Allreduce(MPI_IN_PLACE, Vt_R, d * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    if (info != 0) {
        // Diagonal jitter fallback if V is numerically rank-deficient
        for (int k = 0; k < d; ++k) {
            Vt_R[(size_t)k * d + k] += 1e-12;
        }
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    }

    if (M_local > 0) {
        cblas_dtrsm(
            CblasRowMajor, CblasRight, CblasUpper,
            CblasNoTrans, CblasNonUnit,
            M_local, d, 1.0, Vt_R, d, V, d
        );
    }
}

/**
 * Block Power Iteration (Subspace Iteration) for Sparse Matrix in CSR format.
 * Compatible with read-only (PROT_READ) and out-of-core mmap-backed CSR arrays.
 */
void block_power_iter_split_m(
    const MKL_INT N, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U,
    unsigned int random_state, bool print_time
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
    const int64_t total_nnz = (int64_t)row_ptr[N] - base_idx;
    const size_t  csr_bytes = ((size_t)N + 1) * sizeof(MKL_INT) +
                              (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));

    // Advise OS page cache for sequential streaming over mmap-backed CSR arrays
#ifdef POSIX_MADV_SEQUENTIAL
    advise_mmap_range(row_ptr, ((size_t)N + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
    if (total_nnz > 0) {
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_SEQUENTIAL);
    }
#endif

    // Switch to row-tiled zero-copy CSR streaming if local mmap CSR exceeds per-rank RAM budget
    const int     local_ranks = get_local_node_ranks();
    const size_t  avail_ram   = get_available_ram_bytes();
    const size_t  ram_budget  = (avail_ram / (size_t)local_ranks) / 2;
    const bool    out_of_core = (avail_ram > 0) && (csr_bytes > ram_budget);
    const MKL_INT row_tile    = out_of_core ? ((N < 32768) ? N : 32768) : N;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    // Single MKL handle when CSR fits in page cache (avoids mkl_sparse_optimize mutation)
    sparse_matrix_t X_handle = NULL;
    if (!out_of_core) {
#ifdef POSIX_MADV_WILLNEED
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
        }
#endif
        mkl_sparse_d_create_csr(
            &X_handle,
            SPARSE_INDEX_BASE_ZERO,
            N, M_local,
            (MKL_INT *)row_ptr,
            (MKL_INT *)(row_ptr + 1),
            (MKL_INT *)col_ind,
            (double *)values
        );
    }

    // Check per-rank node RAM budget before allocating V (M_local x d) and Vt_R (d x d)
    const size_t v_elems      = (size_t)M_local * (size_t)d;
    const size_t v_total_bytes = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram = get_available_ram_bytes();
    const size_t per_rank_ram  = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && v_total_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] V + Vt_R (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, v_total_bytes, per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // Allocate V (M_local x d) on 64-byte aligned heap
    double *V    = (double *)aligned_alloc_64(v_elems * sizeof(double));
    double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if (!V || !Vt_R) {
        fprintf(stderr, "[Rank %d] Failed to allocate V (%zu bytes)\n", rank, v_elems * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // Initialize V with independent Gaussian noise per rank (chunked for 32-bit VSL count)
    VSLStreamStatePtr stream;
    vslNewStream(&stream, VSL_BRNG_MT19937, random_state + (unsigned int)rank * 1337u);
    const size_t max_vsl_chunk = 1ULL << 29; // <= 536M elements per VSL call
    for (size_t offset = 0; offset < v_elems; offset += max_vsl_chunk) {
        MKL_INT count = (MKL_INT)((v_elems - offset < max_vsl_chunk) ? (v_elems - offset) : max_vsl_chunk);
        vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, V + offset, 0.0, 1.0);
    }
    vslDeleteStream(&stream);

    // Initial global orthonormalization of V via distributed Cholesky QR (no M_local x d LAPACK QR)
    orthonormalize_distributed_v(M_local, d, V, Vt_R);

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(rank, log_dir, "03b_power_init_V");
    time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

    // Helper macro/loop for zero-copy forward/backward SpMM over mmap-backed CSR
    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "Power Iteration");

        // Step 1a: Forward pass U = X @ V (N x d)
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
        } else {
            for (MKL_INT r0 = 0; r0 < N; r0 += row_tile) {
                MKL_INT r1     = (r0 + row_tile < N) ? (r0 + row_tile) : N;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                // Prefetch next row-tile's mmap pages asynchronously
                if (r1 < N) {
                    MKL_INT r2         = (r1 + row_tile < N) ? (r1 + row_tile) : N;
                    int64_t next_start = (int64_t)row_ptr[r1];
                    int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                    if (next_nnz > 0) {
                        advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                sparse_matrix_t tile_X;
                mkl_sparse_d_create_csr(
                    &tile_X, SPARSE_INDEX_BASE_ZERO,
                    b_rows, M_local,
                    (MKL_INT *)(row_ptr + r0),
                    (MKL_INT *)(row_ptr + r0 + 1),
                    (MKL_INT *)col_ind,
                    (double *)values
                );
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_X, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V, d, d,
                    0.0, U + (size_t)r0 * (size_t)d, d
                );
                mkl_sparse_destroy(tile_X);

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
            mkl_sparse_d_mm(SPARSE_OPERATION_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, U, d, d, 0.0, V, d);
        } else {
            for (MKL_INT r0 = 0; r0 < N; r0 += row_tile) {
                MKL_INT r1     = (r0 + row_tile < N) ? (r0 + row_tile) : N;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < N) {
                    MKL_INT r2         = (r1 + row_tile < N) ? (r1 + row_tile) : N;
                    int64_t next_start = (int64_t)row_ptr[r1];
                    int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                    if (next_nnz > 0) {
                        advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                sparse_matrix_t tile_X;
                mkl_sparse_d_create_csr(
                    &tile_X, SPARSE_INDEX_BASE_ZERO,
                    b_rows, M_local,
                    (MKL_INT *)(row_ptr + r0),
                    (MKL_INT *)(row_ptr + r0 + 1),
                    (MKL_INT *)col_ind,
                    (double *)values
                );
                double beta = (r0 == 0) ? 0.0 : 1.0;
                mkl_sparse_d_mm(
                    SPARSE_OPERATION_TRANSPOSE, 1.0, tile_X, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, U + (size_t)r0 * (size_t)d, d, d,
                    beta, V, d
                );
                mkl_sparse_destroy(tile_X);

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

    // Step 5a: Final Rayleigh-Ritz projection U = X @ V
    cpu_timer_init(&timer, "Step 5a: Local Rayleigh-Ritz SpMM");
    if (!out_of_core) {
        mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
    } else {
        for (MKL_INT r0 = 0; r0 < N; r0 += row_tile) {
            MKL_INT r1     = (r0 + row_tile < N) ? (r0 + row_tile) : N;
            MKL_INT b_rows = r1 - r0;

            sparse_matrix_t tile_X;
            mkl_sparse_d_create_csr(
                &tile_X, SPARSE_INDEX_BASE_ZERO,
                b_rows, M_local,
                (MKL_INT *)(row_ptr + r0),
                (MKL_INT *)(row_ptr + r0 + 1),
                (MKL_INT *)col_ind,
                (double *)values
            );
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_X, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V, d, d,
                0.0, U + (size_t)r0 * (size_t)d, d
            );
            mkl_sparse_destroy(tile_X);
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04e_power_rayleigh_ritz_spmm", dt);

    // Step 5b: AllReduce Rayleigh-Ritz Pass
    cpu_timer_init(&timer, "Step 5b: AllReduce Rayleigh-Ritz Pass");
    MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_allreduce", dt);

    if (X_handle) {
        mkl_sparse_destroy(X_handle);
    }

    // Release mmap-backed CSR pages from OS page cache before kNN allocates Dist_block
#ifdef POSIX_MADV_DONTNEED
    advise_mmap_range(row_ptr, ((size_t)N + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
    if (total_nnz > 0) {
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
    }
#endif

    mem_tracker_log(rank, log_dir, "04b_power_before_free");
    mkl_free(V);
    mkl_free(Vt_R);
}

/**
 * Computes memory-efficient K-nearest neighbor indices for a row-partitioned slice
 * [N_start, N_end) of D_final (N x d) across MPI ranks.
 * Safe when K_nbs is an mmap-backed output file on disk and scales tile size
 * to per-node available RAM across local MPI ranks.
 */
void knn_extract_split_m(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const int d,
    const MKL_INT num_K_nbs, const char *log_dir,
    const double *U, MKL_INT *K_nbs
) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;
    if (N_local <= 0 || N <= 0 || num_K_nbs <= 0 || N_start < 0 || N_end > N) return;

    const MKL_INT actual_k = (num_K_nbs < N) ? num_K_nbs : N;
    CPUTimer timer;
    double   dt = 0.0;

    // Advise sequential write pattern in case K_nbs is file-backed mmap
    if (K_nbs) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(K_nbs, (size_t)N_local * (size_t)num_K_nbs * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
#endif
    }

    // 1. Compute squared row norms across all global rows
    cpu_timer_init(&timer, "kNN Row Norms");
    double *sq_norms = (double *)aligned_alloc_64((size_t)N * sizeof(double));
    if (!sq_norms) {
        fprintf(stderr, "[Rank %d] Failed to allocate kNN sq_norms (%zu bytes)\n",
                rank, (size_t)N * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    #pragma omp parallel for schedule(static)
    for (MKL_INT g = 0; g < N; ++g) {
        double norm_sq = 0.0;
        const double *u_row = U + (size_t)g * (size_t)d;
        for (int k = 0; k < d; ++k) {
            double val = u_row[k];
            norm_sq += val * val;
        }
        sq_norms[g] = norm_sq;
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05a_knn_row_norms", dt);

    // 2. Dynamically bound TILE_SIZE by free node RAM divided by local MPI ranks
    cpu_timer_init(&timer, "kNN Buffer Alloc");
    const int     local_ranks     = get_local_node_ranks();
    const size_t  avail_ram       = get_available_ram_bytes();
    const size_t  per_rank_budget = (avail_ram / (size_t)local_ranks) / 4; // <= 25% free RAM
    const size_t  row_bytes       = (size_t)N * sizeof(double);
    MKL_INT       max_tile        = (MKL_INT)(per_rank_budget / (row_bytes > 0 ? row_bytes : 1));
    if (max_tile < 1)   max_tile = 1;
    if (max_tile > 256) max_tile = 256;

    const MKL_INT TILE_SIZE = (N_local < max_tile) ? N_local : max_tile;
    double *Dist_block = (double *)aligned_alloc_64((size_t)TILE_SIZE * (size_t)N * sizeof(double));
    if (!Dist_block) {
        fprintf(stderr, "[Rank %d] Failed to allocate kNN Dist_block (%zu bytes)\n",
                rank, (size_t)TILE_SIZE * (size_t)N * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    dt = cpu_timer_destroy(&timer);

    mem_tracker_log(rank, log_dir, "05_knn_buffers_allocated");
    time_tracker_log(rank, log_dir, "05b_knn_buffer_alloc", dt);

    double dgemm_sec = 0.0;
    double heap_sec  = 0.0;

    for (MKL_INT local_block_start = 0; local_block_start < N_local; local_block_start += TILE_SIZE) {
        MKL_INT B_curr = (TILE_SIZE < N_local - local_block_start) ? TILE_SIZE : (N_local - local_block_start);
        MKL_INT global_block_start = N_start + local_block_start;
        const double *U_block = U + (size_t)global_block_start * (size_t)d;

        // Compute sub-matrix Gram products G_block (B_curr x N) = U_block * U^T
        const double t_gemm0 = MPI_Wtime();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    B_curr, N, d,
                    1.0, U_block, d,
                    U, d,
                    0.0, Dist_block, N);
        dgemm_sec += (MPI_Wtime() - t_gemm0);

        // 3. Extract Top-K Nearest Neighbors per local row using thread-local max-heaps
        const double t_heap0 = MPI_Wtime();
        #pragma omp parallel
        {
            DistPair *heap = (DistPair *)malloc((size_t)actual_k * sizeof(DistPair));
            if (!heap) {
                fprintf(stderr, "[Rank %d] Failed to allocate thread-local kNN heap (%zu bytes)\n",
                        rank, (size_t)actual_k * sizeof(DistPair));
                MPI_Abort(MPI_COMM_WORLD, -1);
            }

            #pragma omp for schedule(dynamic)
            for (MKL_INT r = 0; r < B_curr; ++r) {
                MKL_INT local_i  = local_block_start + r;
                MKL_INT global_i = global_block_start + r;

                const double *G_row = Dist_block + (size_t)r * (size_t)N;
                double sq_norm_i = sq_norms[global_i];
                MKL_INT *out_row = K_nbs + (size_t)local_i * (size_t)num_K_nbs;

                MKL_INT heap_size = 0;

                for (MKL_INT j = 0; j < N; ++j) {
                    double d_sq = (j == global_i) ? 0.0 : (sq_norm_i + sq_norms[j] - 2.0 * G_row[j]);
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
                    out_row[k] = heap[0].index;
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
        heap_sec += (MPI_Wtime() - t_heap0);

        // Flush/release completed output rows if K_nbs is mmap-backed
        if (K_nbs) {
#ifdef POSIX_MADV_DONTNEED
            advise_mmap_range(
                K_nbs + (size_t)local_block_start * (size_t)num_K_nbs,
                (size_t)B_curr * (size_t)num_K_nbs * sizeof(MKL_INT),
                POSIX_MADV_DONTNEED
            );
#endif
        }
    }

    time_tracker_log(rank, log_dir, "05c_knn_dgemm_comp", dgemm_sec);
    time_tracker_log(rank, log_dir, "05d_knn_heap_comp", heap_sec);

    mem_tracker_log(rank, log_dir, "06_knn_before_free");

    mkl_free(Dist_block);
    mkl_free(sq_norms);
}


void calculate_split_m(
    const MKL_INT N, const MKL_INT M_local,
    const MKL_INT M_global, const int rank,
    const int world_size, const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, MKL_INT *K_nb,
    double *block_power_time, double *knn_time,
    bool print_result, const unsigned int seed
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
    block_power_iter_split_m(
        N, M_local, d, n_iter, row_ptr,
        col_ind, values, log_dir, D_final,
        seed, print_result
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

int save_dist_mat_bin_split_m(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    const int rank, const int world_size,
    double *save_time, bool print_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Save KNN indices");

    MKL_INT N_start = 0, N_end = 0;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;

    // Header format: N (int32_t), seed (uint32_t), d (int32_t), n_iter (int32_t), num_K_nbs (int32_t)
    const size_t header_size = 5 * sizeof(int32_t); // 20 bytes

    // 1. Rank 0 creates/truncates file and writes 32-bit binary header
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

        char header_buf[32];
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

    // Wait until Rank 0 finishes creating the file and writing the header
    MPI_Barrier(MPI_COMM_WORLD);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "08a_save_header_barrier", step_dt);

    // 2. Convert local MKL_INT indices to int32_t buffer and pwrite at N_start offset
    cpu_timer_init(&step_timer, "Save Convert pwrite");
    const size_t total_elements = (size_t)N_local * (size_t)num_K_nbs;
    if (total_elements > 0) {
        const size_t total_bytes  = total_elements * sizeof(int32_t);
        const int    local_ranks  = get_local_node_ranks();
        const size_t avail_ram    = get_available_ram_bytes();
        const size_t per_rank_ram = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && total_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] int32_t output buffer (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, total_bytes, per_rank_ram);
            return 1;
        }

        int32_t *K_nb_32 = (int32_t *)malloc(total_bytes);
        if (!K_nb_32) {
            fprintf(stderr, "Rank %d failed to allocate int32_t conversion buffer\n", rank);
            return 1;
        }

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total_elements; ++i) {
            K_nb_32[i] = (int32_t)K_nb[i];
        }

        int fd = open(file_path, O_WRONLY);
        if (fd < 0) {
            fprintf(stderr, "Rank %d failed opening file for pwrite\n", rank);
            free(K_nb_32);
            return 1;
        }

        off_t       target_offset = (off_t)header_size + ((off_t)N_start * (off_t)num_K_nbs * (off_t)sizeof(int32_t));
        size_t      bytes_written = 0;
        const char *byte_ptr      = (const char *)K_nb_32;

        while (bytes_written < total_bytes) {
            ssize_t ret = pwrite(
                fd, byte_ptr + bytes_written,
                total_bytes - bytes_written,
                target_offset + (off_t)bytes_written
            );

            if (ret <= 0) {
                fprintf(stderr, "Rank %d error writing payload at offset %lld\n", rank, (long long)target_offset);
                close(fd);
                free(K_nb_32);
                return 1;
            }
            bytes_written += (size_t)ret;
        }

        close(fd);
        mem_tracker_log(rank, log_dir, "08_save_bin_with_int32_buf");
        free(K_nb_32);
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
