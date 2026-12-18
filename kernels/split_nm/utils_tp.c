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

/**
 * 2D Block Power Iteration (Subspace Iteration) for Checkerboard-Partitioned Matrix
 * stored transposed as X_local^T (M_local x N_local) in CSR format.
 * U_local has shape (N_local x d).
 * Compatible with read-only (PROT_READ) and out-of-core mmap-backed CSR arrays.
 */
void block_power_iter_split_nm_tp(
    const MKL_INT N_local, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U_local,
    const int col_id, MPI_Comm row_comm,
    MPI_Comm col_comm, unsigned int random_state
) {
    if (d <= 0) return;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const bool has_tile_data = (N_local > 0 && M_local > 0 && row_ptr != NULL);

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init V (2D)");

    const int64_t base_idx  = has_tile_data ? (int64_t)row_ptr[0] : 0;
    const int64_t total_nnz = has_tile_data ? ((int64_t)row_ptr[M_local] - base_idx) : 0;
    const size_t  csr_bytes = has_tile_data
        ? (((size_t)M_local + 1) * sizeof(MKL_INT) +
           (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double)))
        : 0;

    if (has_tile_data) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(row_ptr, ((size_t)M_local + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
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
    const bool    out_of_core = has_tile_data && (csr_bytes > ram_budget);
    const MKL_INT row_tile    = out_of_core ? ((M_local < 32768) ? M_local : 32768) : M_local;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    // Single MKL handle for X_local^T (M_local x N_local) when CSR fits in page cache
    sparse_matrix_t Xt_handle = NULL;
    if (has_tile_data && !out_of_core) {
#ifdef POSIX_MADV_WILLNEED
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
        }
#endif
        mkl_sparse_d_create_csr(
            &Xt_handle,
            SPARSE_INDEX_BASE_ZERO,
            M_local, N_local,
            (MKL_INT *)row_ptr,
            (MKL_INT *)(row_ptr + 1),
            (MKL_INT *)col_ind,
            (double *)values
        );
    }

    // Check per-rank node RAM budget before allocating V_local (M_local x d) and Vt_R (d x d)
    const size_t u_elems       = (N_local > 0) ? ((size_t)N_local * (size_t)d) : 0;
    const size_t v_elems       = (M_local > 0) ? ((size_t)M_local * (size_t)d) : 0;
    const size_t v_total_bytes = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram = get_available_ram_bytes();
    const size_t per_rank_ram  = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && v_total_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] V_local + Vt_R (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, v_total_bytes, per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // Allocate V_local (M_local x d) on 64-byte aligned heap
    double *V_local = (v_elems > 0) ? (double *)aligned_alloc_64(v_elems * sizeof(double)) : NULL;
    double *Vt_R    = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if ((v_elems > 0 && !V_local) || !Vt_R) {
        fprintf(stderr, "[Rank %d] Failed to allocate V_local (%zu bytes)\n", rank, v_elems * sizeof(double));
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // Seeding by col_id ensures all ranks in col_comm start with identical V_local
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

    const size_t max_mpi_chunk = (size_t)INT_MAX;

    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "2D Power Iteration");

        // Step 1a: Local Forward Pass U_partial = (X_local^T)^T @ V_local (N_local x d)
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
        if (!has_tile_data) {
            if (N_local > 0 && U_local) {
                memset(U_local, 0, u_elems * sizeof(double));
            }
        } else if (!out_of_core) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d, 0.0, U_local, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
                MKL_INT b_rows = (M_local - r0 < row_tile) ? (M_local - r0) : row_tile;
                MKL_INT r1     = r0 + b_rows;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M_local) {
                    MKL_INT next_rows  = (M_local - r1 < row_tile) ? (M_local - r1) : row_tile;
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
                    SPARSE_LAYOUT_ROW_MAJOR, V_local + (size_t)r0 * (size_t)d, d, d,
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
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

        // Step 1b: Row AllReduce (sum across P_c column blocks, chunked for 32-bit MPI count)
        cpu_timer_init(&timer, "Step 1b: Row AllReduce Forward Pass");
        if (u_elems > 0) {
            for (size_t offset = 0; offset < u_elems; offset += max_mpi_chunk) {
                int count = (int)((u_elems - offset < max_mpi_chunk) ? (u_elems - offset) : max_mpi_chunk);
                MPI_Allreduce(MPI_IN_PLACE, U_local + offset, count, MPI_DOUBLE, MPI_SUM, row_comm);
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04b_power_forward_row_allreduce", iter, dt);

        // Step 2a: Local Backward Pass V_partial = X_local^T @ U_local (M_local x d)
        cpu_timer_init(&timer, "Step 2a: Local Backward SpMM");
        if (!has_tile_data) {
            if (v_elems > 0 && V_local) {
                memset(V_local, 0, v_elems * sizeof(double));
            }
        } else if (!out_of_core) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Xt_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, U_local, d, d, 0.0, V_local, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
                MKL_INT b_rows = (M_local - r0 < row_tile) ? (M_local - r0) : row_tile;
                MKL_INT r1     = r0 + b_rows;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M_local) {
                    MKL_INT next_rows  = (M_local - r1 < row_tile) ? (M_local - r1) : row_tile;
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
                    0.0, V_local + (size_t)r0 * (size_t)d, d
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

        // Step 2b: Column AllReduce (sum across P_r row blocks, chunked for 32-bit MPI count)
        cpu_timer_init(&timer, "Step 2b: Col AllReduce Backward Pass");
        if (v_elems > 0) {
            for (size_t offset = 0; offset < v_elems; offset += max_mpi_chunk) {
                int count = (int)((v_elems - offset < max_mpi_chunk) ? (v_elems - offset) : max_mpi_chunk);
                MPI_Allreduce(MPI_IN_PLACE, V_local + offset, count, MPI_DOUBLE, MPI_SUM, col_comm);
            }
        }
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04d_power_backward_col_allreduce", iter, dt);

        // Step 3: Orthonormalize V_local across row_comm via Distributed Cholesky QR
        cpu_timer_init(&timer, "Step 3: 2D Cholesky QR");
        orthonormalize_v_2d(M_local, d, V_local, Vt_R, row_comm);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(rank, log_dir, "04e_power_cholesky_qr", iter, dt);

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    // Step 4a: Final Rayleigh-Ritz Projection U_partial = (X_local^T)^T @ V_local
    cpu_timer_init(&timer, "Step 4a: Local Rayleigh-Ritz SpMM");
    if (!has_tile_data) {
        if (N_local > 0 && U_local) {
            memset(U_local, 0, u_elems * sizeof(double));
        }
    } else if (!out_of_core) {
        mkl_sparse_d_mm(
            SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
            SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d, 0.0, U_local, d
        );
    } else {
        for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
            MKL_INT b_rows = (M_local - r0 < row_tile) ? (M_local - r0) : row_tile;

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
                SPARSE_LAYOUT_ROW_MAJOR, V_local + (size_t)r0 * (size_t)d, d, d,
                beta, U_local, d
            );
            mkl_sparse_destroy(tile_Xt);
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_spmm", dt);

    // Step 4b: Row AllReduce Rayleigh-Ritz Pass
    cpu_timer_init(&timer, "Step 4b: Row AllReduce Rayleigh-Ritz");
    if (u_elems > 0) {
        for (size_t offset = 0; offset < u_elems; offset += max_mpi_chunk) {
            int count = (int)((u_elems - offset < max_mpi_chunk) ? (u_elems - offset) : max_mpi_chunk);
            MPI_Allreduce(MPI_IN_PLACE, U_local + offset, count, MPI_DOUBLE, MPI_SUM, row_comm);
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04g_power_rayleigh_ritz_row_allreduce", dt);

    if (Xt_handle) {
        mkl_sparse_destroy(Xt_handle);
    }

    if (has_tile_data) {
#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(row_ptr, ((size_t)M_local + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
        }
#endif
    }

    mem_tracker_log(rank, log_dir, "04b_power_before_free");
    if (V_local) mkl_free(V_local);
    if (Vt_R)    mkl_free(Vt_R);
}
