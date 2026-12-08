#define _XOPEN_SOURCE 700

#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>

#include "kernels.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct {
    int      P_r;
    int      P_c;
    int      row_id;   // [0 .. P_r - 1]
    int      col_id;   // [0 .. P_c - 1]
    MPI_Comm row_comm; // P_c ranks sharing the same sample rows
    MPI_Comm col_comm; // P_r ranks sharing the same SNP columns
} Grid2D;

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
 * Selects P_r x P_c = world_size minimizing (N / P_r + M / P_c)
 * to balance row and column AllReduce communication volumes.
 */
static void choose_2d_grid_dims(
    const int world_size, const MKL_INT N, const MKL_INT M,
    int *out_Pr, int *out_Pc
) {
    int best_Pr = 1;
    int best_Pc = world_size;
    double best_cost = (double)N + (double)M / (double)world_size;

    for (int pr = 1; pr * pr <= world_size; ++pr) {
        if (world_size % pr != 0) continue;
        int pc = world_size / pr;

        double cost_a = (double)N / (double)pr + (double)M / (double)pc;
        if (cost_a < best_cost) {
            best_cost = cost_a;
            best_Pr   = pr;
            best_Pc   = pc;
        }

        double cost_b = (double)N / (double)pc + (double)M / (double)pr;
        if (cost_b < best_cost) {
            best_cost = cost_b;
            best_Pr   = pc;
            best_Pc   = pr;
        }
    }

    *out_Pr = best_Pr;
    *out_Pc = best_Pc;
}

/**
 * Initializes 2D process grid communicators (row_comm of size P_c, col_comm of size P_r).
 */
static void init_2d_grid(
    const int rank, const int world_size,
    const MKL_INT N, const MKL_INT M,
    Grid2D *grid
) {
    choose_2d_grid_dims(world_size, N, M, &grid->P_r, &grid->P_c);
    grid->row_id = rank / grid->P_c;
    grid->col_id = rank % grid->P_c;

    MPI_Comm_split(MPI_COMM_WORLD, grid->row_id, grid->col_id, &grid->row_comm);
    MPI_Comm_split(MPI_COMM_WORLD, grid->col_id, grid->row_id, &grid->col_comm);
}

static void free_2d_grid(Grid2D *grid) {
    if (grid->row_comm != MPI_COMM_NULL) MPI_Comm_free(&grid->row_comm);
    if (grid->col_comm != MPI_COMM_NULL) MPI_Comm_free(&grid->col_comm);
}

/**
 * Partitions N samples across P_r row groups aligned to 4-sample (.bed byte)
 * boundaries so every row group starts at bit 0 of byte (N_start / 4).
 */
static void get_row_range_4aligned(
    const MKL_INT N, const int row_id, const int P_r,
    MKL_INT *N_start, MKL_INT *N_end
) {
    if (N <= 0 || P_r <= 0) {
        *N_start = 0;
        *N_end   = 0;
        return;
    }

    const MKL_INT num_blocks  = (N + 3) / 4;
    const MKL_INT base_blocks = num_blocks / P_r;
    const MKL_INT rem_blocks  = num_blocks % P_r;

    const MKL_INT b_start = (MKL_INT)row_id * base_blocks +
                            ((MKL_INT)row_id < rem_blocks ? (MKL_INT)row_id : rem_blocks);
    const MKL_INT b_end   = b_start + base_blocks +
                            ((MKL_INT)row_id < rem_blocks ? 1 : 0);

    MKL_INT s = b_start * 4;
    MKL_INT e = b_end * 4;
    if (s > N) s = N;
    if (e > N) e = N;

    *N_start = s;
    *N_end   = e;
}

/**
 * Contiguous 1D range partitioning for elements [0, total) across num_parts.
 */
static void get_contiguous_range(
    const MKL_INT total, const int part_id, const int num_parts,
    MKL_INT *start, MKL_INT *end
) {
    if (total <= 0 || num_parts <= 0) {
        *start = 0;
        *end   = 0;
        return;
    }

    const MKL_INT base = total / num_parts;
    const MKL_INT rem  = total % num_parts;

    *start = (MKL_INT)part_id * base + ((MKL_INT)part_id < rem ? (MKL_INT)part_id : rem);
    *end   = *start + base + ((MKL_INT)part_id < rem ? 1 : 0);
}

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

/**
 * 2D Block Power Iteration (Subspace Iteration) for Checkerboard-Partitioned CSR Matrix.
 * X_local has shape (N_local x M_local), U_local has shape (N_local x d).
 * Compatible with read-only (PROT_READ) and out-of-core mmap-backed CSR arrays.
 */
void block_power_iter_split_nm(
    const MKL_INT N_local, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U_local,
    const int col_id, MPI_Comm row_comm, MPI_Comm col_comm,
    unsigned int random_state, bool print_time
) {
    if (d <= 0) return;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const bool has_tile_data = (N_local > 0 && M_local > 0 && row_ptr != NULL);

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init V (2D)");

    const int64_t base_idx  = has_tile_data ? (int64_t)row_ptr[0] : 0;
    const int64_t total_nnz = has_tile_data ? ((int64_t)row_ptr[N_local] - base_idx) : 0;
    const size_t  csr_bytes = has_tile_data
        ? (((size_t)N_local + 1) * sizeof(MKL_INT) +
           (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double)))
        : 0;

    if (has_tile_data) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(row_ptr, ((size_t)N_local + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_SEQUENTIAL);
        }
#endif
    }

    const int     local_ranks = get_local_node_ranks();
    const size_t  avail_ram   = get_available_ram_bytes();
    const size_t  ram_budget  = (avail_ram / (size_t)local_ranks) / 2;
    const bool    out_of_core = has_tile_data && (csr_bytes > ram_budget);
    const MKL_INT row_tile    = out_of_core ? ((N_local < 32768) ? N_local : 32768) : N_local;

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    sparse_matrix_t X_handle = NULL;
    if (has_tile_data && !out_of_core) {
#ifdef POSIX_MADV_WILLNEED
        if (total_nnz > 0) {
            advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
            advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
        }
#endif
        mkl_sparse_d_create_csr(
            &X_handle,
            SPARSE_INDEX_BASE_ZERO,
            N_local, M_local,
            (MKL_INT *)row_ptr,
            (MKL_INT *)(row_ptr + 1),
            (MKL_INT *)col_ind,
            (double *)values
        );
    }

    // Check per-rank node RAM budget before allocating V_local (M_local x d) and Vt_R (d x d)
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

    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "2D Power Iteration");

        // Step 1a: Local Forward Pass U_partial = X_local @ V_local (N_local x d)
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
        if (!has_tile_data) {
            if (N_local > 0 && U_local) {
                memset(U_local, 0, (size_t)N_local * (size_t)d * sizeof(double));
            }
        } else if (!out_of_core) {
            mkl_sparse_d_mm(
                SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d, 0.0, U_local, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < N_local; r0 += row_tile) {
                MKL_INT r1     = (r0 + row_tile < N_local) ? (r0 + row_tile) : N_local;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < N_local) {
                    MKL_INT r2         = (r1 + row_tile < N_local) ? (r1 + row_tile) : N_local;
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
                    SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d,
                    0.0, U_local + (size_t)r0 * (size_t)d, d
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

        // Step 1b: Row AllReduce (sum across P_c column blocks)
        cpu_timer_init(&timer, "Step 1b: Row AllReduce Forward Pass");
        if (N_local > 0) {
            MPI_Allreduce(MPI_IN_PLACE, U_local, (int)(N_local * d), MPI_DOUBLE, MPI_SUM, row_comm);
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
                SPARSE_OPERATION_TRANSPOSE, 1.0, X_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, U_local, d, d, 0.0, V_local, d
            );
        } else {
            for (MKL_INT r0 = 0; r0 < N_local; r0 += row_tile) {
                MKL_INT r1     = (r0 + row_tile < N_local) ? (r0 + row_tile) : N_local;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < N_local) {
                    MKL_INT r2         = (r1 + row_tile < N_local) ? (r1 + row_tile) : N_local;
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
                    SPARSE_LAYOUT_ROW_MAJOR, U_local + (size_t)r0 * (size_t)d, d, d,
                    beta, V_local, d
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

        // Step 2b: Column AllReduce (sum across P_r row blocks)
        cpu_timer_init(&timer, "Step 2b: Col AllReduce Backward Pass");
        if (v_elems > 0) {
            MPI_Allreduce(MPI_IN_PLACE, V_local, (int)v_elems, MPI_DOUBLE, MPI_SUM, col_comm);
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

    // Step 4a: Final Rayleigh-Ritz Projection U_partial = X_local @ V_local
    cpu_timer_init(&timer, "Step 4a: Local Rayleigh-Ritz SpMM");
    if (!has_tile_data) {
        if (N_local > 0 && U_local) {
            memset(U_local, 0, (size_t)N_local * (size_t)d * sizeof(double));
        }
    } else if (!out_of_core) {
        mkl_sparse_d_mm(
            SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
            SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d, 0.0, U_local, d
        );
    } else {
        for (MKL_INT r0 = 0; r0 < N_local; r0 += row_tile) {
            MKL_INT r1     = (r0 + row_tile < N_local) ? (r0 + row_tile) : N_local;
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
                SPARSE_LAYOUT_ROW_MAJOR, V_local, d, d,
                0.0, U_local + (size_t)r0 * (size_t)d, d
            );
            mkl_sparse_destroy(tile_X);
        }
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_spmm", dt);

    // Step 4b: Row AllReduce Rayleigh-Ritz Pass
    cpu_timer_init(&timer, "Step 4b: Row AllReduce Rayleigh-Ritz");
    if (N_local > 0) {
        MPI_Allreduce(MPI_IN_PLACE, U_local, (int)(N_local * d), MPI_DOUBLE, MPI_SUM, row_comm);
    }
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04g_power_rayleigh_ritz_row_allreduce", dt);

    if (X_handle) {
        mkl_sparse_destroy(X_handle);
    }

    if (has_tile_data) {
#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(row_ptr, ((size_t)N_local + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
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

/**
 * Computes exact K-nearest neighbor indices across all global N rows.
 * Because U_local (N_local x d) is replicated across row_comm (size P_c),
 * query rows [N_start, N_end) are sub-partitioned across col_id in [0, P_c)
 * so all P_r * P_c ranks compute disjoint query slices (~N / world_size each)
 * while streaming candidate U slices along col_comm.
 */
void knn_extract_split_nm(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT sub_start_off,
    const MKL_INT sub_end_off, const int d,
    const MKL_INT num_K_nbs, const char *log_dir,
    const double *U_local, MKL_INT *K_nbs_sub,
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
        advise_mmap_range(K_nbs_sub, (size_t)N_sub * (size_t)num_K_nbs * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
#endif
    }

    // Check per-rank node RAM budget before allocating norm buffers
    cpu_timer_init(&timer, "2D kNN Norms & Allgatherv");
    const int    local_ranks      = get_local_node_ranks();
    const size_t avail_ram        = get_available_ram_bytes();
    const size_t per_rank_ram     = avail_ram / (size_t)local_ranks;
    const size_t norm_alloc_bytes = ((size_t)N + (N_local > 0 ? (size_t)N_local : 0)) * sizeof(double);
    if (avail_ram > 0 && norm_alloc_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] kNN norm buffers (%zu bytes) exceed per-rank available RAM (%zu bytes)\n",
                rank, norm_alloc_bytes, per_rank_ram);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // 1. Gather global squared row norms across col_comm (size P_r)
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

    // 2. Size query-row tile (B_TILE) and source-row tile (SRC_TILE) to per-rank RAM budget
    cpu_timer_init(&timer, "2D kNN Buffer Alloc");
    const size_t cur_avail_ram   = get_available_ram_bytes();
    const size_t per_rank_budget = (cur_avail_ram / (size_t)local_ranks) / 4; // <= 25% free RAM

    MKL_INT src_tile = (MKL_INT)(per_rank_budget / (2 * ((size_t)256 * sizeof(double) + (size_t)d * sizeof(double))));
    if (src_tile < 256)   src_tile = 256;
    if (src_tile > 32768) src_tile = 32768;
    if (src_tile > N)     src_tile = N;

    size_t  dist_row_bytes = (size_t)src_tile * sizeof(double);
    MKL_INT max_b_tile     = (MKL_INT)((per_rank_budget / 2) / (dist_row_bytes > 0 ? dist_row_bytes : 1));
    if (max_b_tile < 1)   max_b_tile = 1;
    if (max_b_tile > 256) max_b_tile = 256;

    const MKL_INT B_TILE = (N_sub > 0 && N_sub < max_b_tile) ? N_sub : max_b_tile;

    // Check per-rank node RAM budget before allocating heaps + streaming tiles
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

    // 3. Stream candidate U slices along col_comm (across all P_r row groups)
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

    // 4. Extract sorted neighbor indices into K_nbs_sub
    cpu_timer_init(&timer, "2D kNN Heap Extract");
    if (N_sub > 0 && K_nbs_sub) {
        #pragma omp parallel for schedule(static)
        for (MKL_INT sub_i = 0; sub_i < N_sub; ++sub_i) {
            DistPair *heap    = all_heaps + (size_t)sub_i * (size_t)actual_k;
            MKL_INT  *out_row = K_nbs_sub + (size_t)sub_i * (size_t)num_K_nbs;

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

#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(
            K_nbs_sub,
            (size_t)N_sub * (size_t)num_K_nbs * sizeof(MKL_INT),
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

int load_plink_split_nm(
    const char *prefix, const char *log_dir,
    const Grid2D *grid, const MKL_INT N,
    const MKL_INT M_global, double *load_time,
    MKL_INT *out_N_start, MKL_INT *out_N_end,
    MKL_INT *out_M_local, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values, bool print_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time (mmap split_nm)");

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    char path_buf[512];

    // --- STEP 1: Compute 2D Row and Column Partitions ---
    MKL_INT N_start = 0, N_end = 0;
    get_row_range_4aligned(N, grid->row_id, grid->P_r, &N_start, &N_end);
    const MKL_INT N_local = N_end - N_start;

    MKL_INT j_start = 0, j_end = 0;
    get_contiguous_range(M_global, grid->col_id, grid->P_c, &j_start, &j_end);
    const MKL_INT M_local = j_end - j_start;

    if (N_local == 0 || M_local == 0) {
        MKL_INT *row_ptr = (MKL_INT *)calloc((size_t)N_local + 1, sizeof(MKL_INT));
        if (!row_ptr) return -4;

        *load_time   = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

        *out_N_start = N_start;
        *out_N_end   = N_end;
        *out_M_local = M_local;
        *out_nnz     = 0;
        *out_row_ptr = row_ptr;
        *out_col_ind = NULL;
        *out_values  = NULL;
        return 0;
    }

    const size_t bytes_per_snp = ((size_t)N + 3) / 4;
    const off_t  byte_offset   = 3 + (off_t)j_start * (off_t)bytes_per_snp;
    const size_t local_bytes   = (size_t)M_local * bytes_per_snp;

    // --- STEP 2: Open .bed, Validate Header & Size, and Page-Aligned Column mmap ---
    snprintf(path_buf, sizeof(path_buf), "%s/data.bed", prefix);
    int fd = open(path_buf, O_RDONLY);
    if (fd < 0) return -2;

    unsigned char header[3];
    if (pread(fd, header, 3, 0) != 3 ||
        header[0] != 0x6C || header[1] != 0x1B || header[2] != 0x01) {
        close(fd);
        return -3;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < byte_offset + (off_t)local_bytes) {
        close(fd);
        return -5;
    }

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    const off_t  page_mask      = ~(off_t)(page_size - 1);
    const off_t  aligned_offset = byte_offset & page_mask;
    const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
    const size_t map_len        = local_bytes + page_delta;

    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
    close(fd);
    if (mapped == MAP_FAILED) {
        return -4;
    }

    if (bytes_per_snp > (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_RANDOM
        posix_madvise(mapped, map_len, POSIX_MADV_RANDOM);
#endif
    } else {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    }

    const unsigned char *raw_buf = (const unsigned char *)mapped + page_delta;

    // --- STEP 3: Build Local (N_local x M_local) CSR Directly from Mapped Tile ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ (2D)");
    const int    local_ranks      = get_local_node_ranks();
    const size_t avail_ram        = get_available_ram_bytes();
    const size_t per_rank_ram     = avail_ram / (size_t)local_ranks;
    const size_t row_counts_bytes = (size_t)N_local * sizeof(MKL_INT);

    if (avail_ram > 0 && row_counts_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] row_counts (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, row_counts_bytes, per_rank_ram);
        munmap(mapped, map_len);
        return -4;
    }

    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N_local, sizeof(MKL_INT));
    if (!row_counts) {
        munmap(mapped, map_len);
        return -4;
    }

    const MKL_INT b_start         = N_start / 4;
    const MKL_INT b_end           = (N_end + 3) / 4;
    const bool    has_tail        = (N_end == N) && ((N % 4) != 0);
    const MKL_INT full_bytes      = has_tail ? (b_end - b_start - 1) : (b_end - b_start);
    const MKL_INT tail_local_base = full_bytes * 4;
    MKL_INT       total_nnz       = 0;

    // Pass 1: Count non-zeros per local row across local columns [0 .. M_local - 1]
    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_slice = raw_buf + (size_t)j * bytes_per_snp + (size_t)b_start;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            uint8_t byte = snp_slice[b];
            MKL_INT li   = b * 4;

            uint8_t c0 = (byte >> 1) & 0x01;
            uint8_t c1 = (byte >> 3) & 0x01;
            uint8_t c2 = (byte >> 5) & 0x01;
            uint8_t c3 = (byte >> 7) & 0x01;

            row_counts[li]     += c0;
            row_counts[li + 1] += c1;
            row_counts[li + 2] += c2;
            row_counts[li + 3] += c3;
            total_nnz += (c0 + c1 + c2 + c3);
        }

        if (has_tail) {
            uint8_t last_byte = snp_slice[full_bytes];
            for (MKL_INT li = tail_local_base; li < N_local; ++li) {
                uint8_t c = (last_byte >> ((li - tail_local_base) * 2 + 1)) & 0x01;
                row_counts[li] += c;
                total_nnz += c;
            }
        }
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02a_load_plink_pass1_nnz", step_dt);

    // Check per-rank node RAM budget before allocating CSR arrays + scratch cursor
    cpu_timer_init(&step_timer, "Load Pass 2 CSR (2D)");
    const size_t nnz_alloc_elems = (total_nnz > 0) ? (size_t)total_nnz : 1;
    const size_t csr_alloc_bytes =
        ((size_t)N_local + 1) * sizeof(MKL_INT) +
        nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double)) +
        (size_t)N_local * sizeof(MKL_INT);

    const size_t cur_avail_ram    = get_available_ram_bytes();
    const size_t cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] Local CSR allocation (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, csr_alloc_bytes, cur_per_rank_ram);
        free(row_counts);
        munmap(mapped, map_len);
        return -4;
    }

    MKL_INT *row_ptr  = (MKL_INT *)malloc(((size_t)N_local + 1) * sizeof(MKL_INT));
    MKL_INT *col_ind  = (MKL_INT *)malloc(nnz_alloc_elems * sizeof(MKL_INT));
    double  *values   = (double *)malloc(nnz_alloc_elems * sizeof(double));
    MKL_INT *curr_pos = (MKL_INT *)malloc((size_t)N_local * sizeof(MKL_INT));

    if (!row_ptr || !col_ind || !values || !curr_pos) {
        free(row_counts);
        free(row_ptr);
        free(col_ind);
        free(values);
        free(curr_pos);
        munmap(mapped, map_len);
        return -4;
    }

    row_ptr[0] = 0;
    for (MKL_INT li = 0; li < N_local; ++li) {
        row_ptr[li + 1] = row_ptr[li] + row_counts[li];
        curr_pos[li]    = row_ptr[li];
    }
    free(row_counts);

    // Pass 2: Populate local column indices [0 .. M_local - 1] and genotype values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_slice = raw_buf + (size_t)j * bytes_per_snp + (size_t)b_start;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            uint8_t byte = snp_slice[b];
            MKL_INT li   = b * 4;

            uint8_t b0 = byte & 0x03;
            uint8_t b1 = (byte >> 2) & 0x03;
            uint8_t b2 = (byte >> 4) & 0x03;
            uint8_t b3 = (byte >> 6) & 0x03;

            if (b0 & 0x02) {
                MKL_INT idx  = curr_pos[li]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b0];
            }
            if (b1 & 0x02) {
                MKL_INT idx  = curr_pos[li + 1]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b1];
            }
            if (b2 & 0x02) {
                MKL_INT idx  = curr_pos[li + 2]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b2];
            }
            if (b3 & 0x02) {
                MKL_INT idx  = curr_pos[li + 3]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b3];
            }
        }

        if (has_tail) {
            uint8_t last_byte = snp_slice[full_bytes];
            for (MKL_INT li = tail_local_base; li < N_local; ++li) {
                uint8_t bits = (last_byte >> ((li - tail_local_base) * 2)) & 0x03;
                if (bits & 0x02) {
                    MKL_INT idx  = curr_pos[li]++;
                    col_ind[idx] = j;
                    values[idx]  = GENO_LUT[bits];
                }
            }
        }
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02b_load_plink_pass2_csr", step_dt);

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    munmap(mapped, map_len);
    free(curr_pos);

    *load_time   = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

    *out_N_start = N_start;
    *out_N_end   = N_end;
    *out_M_local = M_local;
    *out_nnz     = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values  = values;

    return 0;
}

int save_dist_mat_bin_split_nm(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT global_sub_start,
    const MKL_INT N_sub, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb_sub,
    const int rank, double *save_time, bool print_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Save KNN indices");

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

    MPI_Barrier(MPI_COMM_WORLD);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "08a_save_header_barrier", step_dt);

    // 2. Each rank writes its disjoint [global_sub_start, global_sub_start + N_sub) slice
    cpu_timer_init(&step_timer, "Save Convert pwrite");
    const size_t total_elements = (N_sub > 0) ? ((size_t)N_sub * (size_t)num_K_nbs) : 0;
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
            K_nb_32[i] = (int32_t)K_nb_sub[i];
        }

        int fd = open(file_path, O_WRONLY);
        if (fd < 0) {
            fprintf(stderr, "Rank %d failed opening file for pwrite\n", rank);
            free(K_nb_32);
            return 1;
        }

        off_t       target_offset = (off_t)header_size + ((off_t)global_sub_start * (off_t)num_K_nbs * (off_t)sizeof(int32_t));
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

int run_split_nm(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
) {
    CPUTimer timer, stage_timer;
    double   stage_dt = 0.0;

    mem_tracker_log(rank, log_dir, "01_start");
    time_tracker_init(rank, log_dir);

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    // 1. Parse global dimensions on Rank 0 and build 2D process grid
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

    Grid2D grid;
    init_2d_grid(rank, world_size, N, M_global, &grid);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "01a_meta_bcast_grid_init", stage_dt);

    if (rank == 0) {
        printf("Initialized 2D process grid: %d x %d (P_r=%d, P_c=%d)\n",
               grid.P_r, grid.P_c, grid.P_r, grid.P_c);
    }

    // 2. Load 2D (N_local x M_local) CSR tile via page-aligned .bed mmap
    MKL_INT  N_start = 0, N_end = 0, M_local = 0, local_nnz = 0;
    MKL_INT *row_ptr = NULL;
    MKL_INT *col_ind = NULL;
    double  *values  = NULL;

    int err_data = load_plink_split_nm(
        read_prefix, log_dir, &grid, N, M_global,
        load_data_time, &N_start, &N_end,
        &M_local, &local_nnz, &row_ptr,
        &col_ind, &values, rank == 0
    );

    mem_tracker_log(rank, log_dir, "03_after_load_plink");

    if (err_data) {
        if (row_ptr) free(row_ptr);
        if (col_ind) free(col_ind);
        if (values)  free(values);
        free_2d_grid(&grid);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return err_data;
    }

    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;

    printf("Running rank=%d/%d [grid (%d,%d)] with tile %lld x %lld (nnz=%lld)\n",
           rank, world_size, grid.row_id, grid.col_id,
           (long long)N_local, (long long)M_local, (long long)local_nnz);

    // 3. Execute 2D Block Power Iteration
    cpu_timer_init(&stage_timer, "Alloc D_local");
    const size_t d_local_bytes = (N_local > 0) ? ((size_t)N_local * (size_t)d * sizeof(double)) : 0;
    if (d_local_bytes > 0) {
        const int    local_ranks  = get_local_node_ranks();
        const size_t avail_ram    = get_available_ram_bytes();
        const size_t per_rank_ram = avail_ram / (size_t)local_ranks;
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
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "03a_calc_D_local_alloc");
    time_tracker_log(rank, log_dir, "03a_calc_D_local_alloc", stage_dt);

    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_split_nm(
        N_local, M_local, d, n_iter, row_ptr,
        col_ind, values, log_dir, D_local,
        grid.col_id, grid.row_comm, grid.col_comm,
        seed, rank == 0
    );
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "04_block_power_total", *block_power_time);

    if (rank == 0) {
        printf("2D Block Power Iteration completed in: %.4f seconds\n\n", *block_power_time);
    }

    // 4. Sub-partition [N_start, N_end) across col_id in [0, P_c) for zero-duplication kNN
    cpu_timer_init(&stage_timer, "Alloc K_nb_sub");
    MKL_INT sub_start_off = 0, sub_end_off = 0;
    get_contiguous_range(N_local, grid.col_id, grid.P_c, &sub_start_off, &sub_end_off);
    const MKL_INT N_sub      = sub_end_off - sub_start_off;
    const size_t  k_nb_bytes = (N_sub > 0) ? ((size_t)N_sub * (size_t)num_K_nbs * sizeof(MKL_INT)) : 0;

    if (k_nb_bytes > 0) {
        const int    local_ranks  = get_local_node_ranks();
        const size_t avail_ram    = get_available_ram_bytes();
        const size_t per_rank_ram = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && k_nb_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] K_nb_sub (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, k_nb_bytes, per_rank_ram);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    MKL_INT *K_nb_sub = (k_nb_bytes > 0)
        ? (MKL_INT *)aligned_alloc_64(k_nb_bytes)
        : NULL;
    if (k_nb_bytes > 0 && !K_nb_sub) {
        fprintf(stderr, "[Rank %d] Failed to allocate K_nb_sub (%zu bytes)\n", rank, k_nb_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "04c_alloc_K_nb_sub");
    time_tracker_log(rank, log_dir, "04c_alloc_K_nb_sub", stage_dt);

    cpu_timer_init(&timer, "KNN");
    knn_extract_split_nm(
        N, N_start, N_end, sub_start_off, sub_end_off,
        d, num_K_nbs, log_dir, D_local, K_nb_sub, &grid
    );
    *knn_time = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "05_knn_total", *knn_time);

    mem_tracker_log(rank, log_dir, "07_after_knn_split_nm");

    if (rank == 0) {
        printf("2D Distance matrix computation completed in: %.4f seconds\n\n", *knn_time);
        if (K_nb_sub && N_sub >= 5 && num_K_nbs >= 5) {
            printf("Top 5x5 Submatrix of K neighbor indices:\n");
            for (int i = 0; i < 5; ++i) {
                printf("Row %d: [", i);
                for (int j = 0; j < 5; ++j) {
                    printf("%lld%s", (long long)K_nb_sub[(size_t)i * (size_t)num_K_nbs + j], (j == 4) ? "" : ", ");
                }
                printf("]\n");
            }
        }
    }

    // 5. Parallel pwrite of disjoint [N_start + sub_start_off, N_start + sub_end_off) slices
    int save_err = save_dist_mat_bin_split_nm(
        save_path, log_dir, N, N_start + sub_start_off, N_sub,
        seed, d, n_iter, num_K_nbs, K_nb_sub,
        rank, save_time, rank == 0
    );

    cpu_timer_init(&stage_timer, "Global NNZ Allreduce");
    MKL_INT global_nnz = 0;
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "08c_global_nnz_allreduce", stage_dt);

    if (D_local)  mkl_free(D_local);
    if (K_nb_sub) mkl_free(K_nb_sub);
    if (row_ptr)  free(row_ptr);
    if (col_ind)  free(col_ind);
    if (values)   free(values);
    free_2d_grid(&grid);

    *N_glob_out = N;
    *M_glob_out = M_global;
    *nnz_out    = global_nnz;

    mem_tracker_finish(rank, log_dir, world_size);
    time_tracker_finish(rank, log_dir, world_size);
    return save_err;
}
