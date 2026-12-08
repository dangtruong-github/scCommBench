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
#include <unistd.h>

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
    double *U, unsigned int random_state,
    bool print_time
) {
    if (N <= 0 || d <= 0) return;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Handle empty column partitions cleanly without breaking MPI collectives
    if (M_local <= 0 || !row_ptr) {
        double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
        orthonormalize_distributed_v(0, d, NULL, Vt_R);
        for (int iter = 0; iter < n_iter; ++iter) {
            memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
            MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            orthonormalize_distributed_v(0, d, NULL, Vt_R);
        }
        memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
        MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        mkl_free(Vt_R);
        return;
    }

    CPUTimer timer;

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

    // Switch to row-tiled zero-copy CSR streaming if mmap CSR exceeds 50% of free RAM
    const size_t avail_ram   = get_available_ram_bytes();
    const bool   out_of_core = (csr_bytes > avail_ram / 2);
    const MKL_INT row_tile   = out_of_core ? ((N < 32768) ? N : 32768) : N;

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

    // Allocate V (M_local x d) on 64-byte aligned heap
    const size_t v_elems = (size_t)M_local * (size_t)d;
    double *V = (double *)aligned_alloc_64(v_elems * sizeof(double));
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

    // Helper macro/loop for zero-copy forward/backward SpMM over mmap-backed CSR
    for (int iter = 0; iter < n_iter; ++iter) {
        // Step 1a: Forward pass U = X @ V (N x d)
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM", print_time);
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
        } else {
            for (MKL_INT r0 = 0; r0 < N; r0 += row_tile) {
                MKL_INT r1 = (r0 + row_tile < N) ? (r0 + row_tile) : N;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                // Prefetch next row-tile's mmap pages asynchronously
                if (r1 < N) {
                    MKL_INT r2 = (r1 + row_tile < N) ? (r1 + row_tile) : N;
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
        cpu_timer_destroy(&timer);

        // Step 1b: AllReduce Forward Pass (U = sum(U_local))
        cpu_timer_init(&timer, "Step 1b: AllReduce Forward Pass", print_time);
        MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        cpu_timer_destroy(&timer);

        // Step 2: Backward pass V = X^T @ U (M_local x d)
        cpu_timer_init(&timer, "Step 2: Local Backward SpMM", print_time);
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, U, d, d, 0.0, V, d);
        } else {
            for (MKL_INT r0 = 0; r0 < N; r0 += row_tile) {
                MKL_INT r1 = (r0 + row_tile < N) ? (r0 + row_tile) : N;
                MKL_INT b_rows = r1 - r0;

#ifdef POSIX_MADV_WILLNEED
                if (r1 < N) {
                    MKL_INT r2 = (r1 + row_tile < N) ? (r1 + row_tile) : N;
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
        cpu_timer_destroy(&timer);

        // Step 3 & 4: Orthonormalize V in-place via distributed Cholesky QR
        cpu_timer_init(&timer, "Step 3 & 4: Distributed Cholesky QR", print_time);
        orthonormalize_distributed_v(M_local, d, V, Vt_R);
        cpu_timer_destroy(&timer);
    }

    // Step 5a: Final Rayleigh-Ritz projection U = X @ V
    cpu_timer_init(&timer, "Step 5a: Local Rayleigh-Ritz SpMM", print_time);
    if (!out_of_core) {
        mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
    } else {
        for (MKL_INT r0 = 0; r0 < N; r0 += row_tile) {
            MKL_INT r1 = (r0 + row_tile < N) ? (r0 + row_tile) : N;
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
    cpu_timer_destroy(&timer);

    // Step 5b: AllReduce Rayleigh-Ritz Pass
    cpu_timer_init(&timer, "Step 5b: AllReduce Rayleigh-Ritz Pass", print_time);
    MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    cpu_timer_destroy(&timer);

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
    const MKL_INT num_K_nbs,
    const double *U, MKL_INT *K_nbs
) {
    MKL_INT N_local = N_end - N_start;
    if (N_local <= 0 || N <= 0 || num_K_nbs <= 0 || N_start < 0 || N_end > N) return;

    MKL_INT actual_k = (num_K_nbs < N) ? num_K_nbs : N;

    // Advise sequential write pattern in case K_nbs is file-backed mmap
#ifdef POSIX_MADV_SEQUENTIAL
    advise_mmap_range(K_nbs, (size_t)N_local * (size_t)num_K_nbs * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
#endif

    // 1. Compute squared row norms across all global rows
    double *sq_norms = (double *)aligned_alloc_64((size_t)N * sizeof(double));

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

    // 2. Dynamically bound TILE_SIZE by free node RAM divided by local MPI ranks
    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node_comm);
    int local_ranks = 1;
    MPI_Comm_size(node_comm, &local_ranks);
    MPI_Comm_free(&node_comm);

    size_t avail_ram   = get_available_ram_bytes();
    size_t per_rank_budget = (avail_ram / (size_t)(local_ranks > 0 ? local_ranks : 1)) / 4; // <= 25% free RAM
    size_t row_bytes   = (size_t)N * sizeof(double);
    MKL_INT max_tile   = (MKL_INT)(per_rank_budget / (row_bytes > 0 ? row_bytes : 1));
    if (max_tile < 1) max_tile = 1;
    if (max_tile > 256) max_tile = 256;

    const MKL_INT TILE_SIZE = (N_local < max_tile) ? N_local : max_tile;
    double *Dist_block = (double *)aligned_alloc_64((size_t)TILE_SIZE * (size_t)N * sizeof(double));

    for (MKL_INT local_block_start = 0; local_block_start < N_local; local_block_start += TILE_SIZE) {
        MKL_INT B_curr = (TILE_SIZE < N_local - local_block_start) ? TILE_SIZE : (N_local - local_block_start);
        MKL_INT global_block_start = N_start + local_block_start;
        const double *U_block = U + (size_t)global_block_start * (size_t)d;

        // Compute sub-matrix Gram products G_block (B_curr x N) = U_block * U^T
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    B_curr, N, d,
                    1.0, U_block, d,
                    U, d,
                    0.0, Dist_block, N);

        // 3. Extract Top-K Nearest Neighbors per local row using thread-local max-heaps
        #pragma omp parallel
        {
            DistPair *heap = (DistPair *)malloc((size_t)actual_k * sizeof(DistPair));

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
                        heap[heap_size].index = j;
                        heapify_up(heap, heap_size);
                        heap_size++;
                    } else if (d_sq < heap[0].dist_sq) {
                        heap[0].dist_sq = d_sq;
                        heap[0].index = j;
                        heapify_down(heap, actual_k, 0);
                    }
                }

                MKL_INT current_heap_size = actual_k;
                for (MKL_INT k = actual_k - 1; k >= 0; --k) {
                    out_row[k] = heap[0].index;
                    heap[0] = heap[current_heap_size - 1];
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

        // Flush/release completed output rows if K_nbs is mmap-backed
#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(
            K_nbs + (size_t)local_block_start * (size_t)num_K_nbs,
            (size_t)B_curr * (size_t)num_K_nbs * sizeof(MKL_INT),
            POSIX_MADV_DONTNEED
        );
#endif
    }

    mkl_free(Dist_block);
    mkl_free(sq_norms);
}

void calculate_split_m(
    const MKL_INT N, const MKL_INT M_local,
    const MKL_INT M_global, const int rank,
    const int world_size, const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    MKL_INT *K_nb, double *block_power_time, double *knn_time,
    bool print_result, const unsigned int seed
) {
    CPUTimer timer;

    printf("Running rank=%d/%d with M_local=%lld/%lld\n", rank, world_size, (long long)M_local, (long long)M_global);

    // Allocate output matrix D_final (N x d) on 64-byte aligned heap
    const size_t d_final_bytes = (size_t)N * (size_t)d * sizeof(double);
    double *D_final = (d_final_bytes > 0) ? (double *)aligned_alloc_64(d_final_bytes) : NULL;
    if (d_final_bytes > 0 && !D_final) {
        fprintf(stderr, "[Rank %d] Failed to allocate D_final (%zu bytes)\n", rank, d_final_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // 2. Execute Block Power Iteration
    printf("=== Running Block Power Iteration (%d iterations, d=%d) of rank=%d ===\n", n_iter, d, rank);

    cpu_timer_init(&timer, "Block Power Iteration", print_result);
    block_power_iter_split_m(
        N, M_local, d, n_iter, row_ptr,
        col_ind, values, D_final, seed, print_result
    );
    *block_power_time = cpu_timer_destroy(&timer);

    printf("Block Power Iteration rank=%d completed in: %.4f seconds\n\n", rank, *block_power_time);

    // 3. Compute N x N Distance Matrix
    printf("=== Computing Pairwise Distance Matrix (%lld x %lld) of rank=%d ===\n", (long long)N, (long long)N, rank);

    cpu_timer_init(&timer, "KNN", print_result);
    MKL_INT N_start, N_end;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    knn_extract_split_m(N, N_start, N_end, d, num_K_nbs, D_final, K_nb);
    *knn_time = cpu_timer_destroy(&timer);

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

    mkl_free(D_final);
}

int load_plink_split_m(
    const char *prefix, const int rank,
    const int world_size, double *load_time,
    MKL_INT *out_N, MKL_INT *out_M_local,
    MKL_INT *out_M_glob, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values, bool print_time
) {
    CPUTimer timer;
    cpu_timer_init(&timer, "Load data time (mmap)", print_time);

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    // --- STEP 1: Parse global N and M on Rank 0 ---
    if (rank == 0) {
        snprintf(path_buf, sizeof(path_buf), "%s/data.fam", prefix);
        N = count_file_lines(path_buf);

        snprintf(path_buf, sizeof(path_buf), "%s/data.bim", prefix);
        M_global = count_file_lines(path_buf);
    }

    MPI_Bcast(&N, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M_global, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);

    if (N <= 0 || M_global <= 0) return -1;

    // --- STEP 2: Compute Column Range per Rank ---
    MKL_INT base_M = M_global / world_size;
    MKL_INT rem    = M_global % world_size;

    MKL_INT M_local = base_M + (rank < rem ? 1 : 0);
    MKL_INT j_start = rank * base_M + (rank < rem ? rank : rem);

    // Handle edge case where world_size > M_global (mmap fails if length == 0)
    if (M_local == 0) {
        MKL_INT *row_ptr = (MKL_INT *)calloc((size_t)N + 1, sizeof(MKL_INT));
        if (!row_ptr) return -4;

        *load_time   = cpu_timer_destroy(&timer);
        *out_N       = N;
        *out_M_glob  = M_global;
        *out_M_local = 0;
        *out_nnz     = 0;
        *out_row_ptr = row_ptr;
        *out_col_ind = NULL;
        *out_values  = NULL;
        return 0;
    }

    size_t bytes_per_snp = ((size_t)N + 3) / 4;
    off_t  byte_offset   = 3 + (off_t)j_start * (off_t)bytes_per_snp;
    size_t local_bytes   = (size_t)M_local * bytes_per_snp;

    // --- STEP 3: Open .bed, Validate Header & Size, and Page-Aligned mmap ---
    snprintf(path_buf, sizeof(path_buf), "%s/data.bed", prefix);
    int fd = open(path_buf, O_RDONLY);
    if (fd < 0) return -2;

    unsigned char header[3];
    if (pread(fd, header, 3, 0) != 3 ||
        header[0] != 0x6C || header[1] != 0x1B || header[2] != 0x01) {
        close(fd);
        return -3;
    }

    // Verify file bounds before mmap so a truncated .bed cannot trigger SIGBUS
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < byte_offset + (off_t)local_bytes) {
        close(fd);
        return -5;
    }

    // mmap requires offset to be a multiple of the OS page size
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    off_t  page_mask      = ~(off_t)(page_size - 1);
    off_t  aligned_offset = byte_offset & page_mask;
    size_t page_delta     = (size_t)(byte_offset - aligned_offset);
    size_t map_len        = local_bytes + page_delta;

    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
    close(fd); // File descriptor can be closed immediately after mmap
    if (mapped == MAP_FAILED) {
        return -4;
    }

    // Advise kernel for sequential streaming & aggressive page eviction
    #ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
    #endif

    const unsigned char *raw_buf = (const unsigned char *)mapped + page_delta;

    // --- STEP 4: Build Local CSR Matrix Directly from Mapped Pages ---
    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N, sizeof(MKL_INT));
    if (!row_counts) {
        munmap(mapped, map_len);
        return -4;
    }

    const MKL_INT full_bytes = N / 4;
    const MKL_INT tail_base  = full_bytes * 4;
    MKL_INT total_nnz = 0;

    // Pass 1: Count non-zeros per sample row (4 samples unpacked per byte)
    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_ptr = raw_buf + (size_t)j * bytes_per_snp;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            uint8_t byte = snp_ptr[b];
            MKL_INT i = b * 4;

            // Bit 1 is set iff genotype is 0b10 (1.0) or 0b11 (2.0)
            uint8_t c0 = (byte >> 1) & 0x01;
            uint8_t c1 = (byte >> 3) & 0x01;
            uint8_t c2 = (byte >> 5) & 0x01;
            uint8_t c3 = (byte >> 7) & 0x01;

            row_counts[i]     += c0;
            row_counts[i + 1] += c1;
            row_counts[i + 2] += c2;
            row_counts[i + 3] += c3;
            total_nnz += (c0 + c1 + c2 + c3);
        }

        if (tail_base < N) {
            uint8_t last_byte = snp_ptr[full_bytes];
            for (MKL_INT i = tail_base; i < N; ++i) {
                uint8_t c = (last_byte >> ((i - tail_base) * 2 + 1)) & 0x01;
                row_counts[i] += c;
                total_nnz += c;
            }
        }
    }

    // Allocate output CSR arrays
    MKL_INT *row_ptr  = (MKL_INT *)malloc(((size_t)N + 1) * sizeof(MKL_INT));
    MKL_INT *col_ind  = (MKL_INT *)malloc((total_nnz > 0 ? (size_t)total_nnz : 1) * sizeof(MKL_INT));
    double  *values   = (double *)malloc((total_nnz > 0 ? (size_t)total_nnz : 1) * sizeof(double));
    MKL_INT *curr_pos = (MKL_INT *)malloc((size_t)N * sizeof(MKL_INT));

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
    for (MKL_INT i = 0; i < N; ++i) {
        row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        curr_pos[i] = row_ptr[i];
    }
    free(row_counts);

    // Reset sequential read-ahead hint for the second pass over the mapped region
    #ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
    #endif

    // Pass 2: Populate local column indices [0 .. M_local - 1] and values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_ptr = raw_buf + (size_t)j * bytes_per_snp;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            uint8_t byte = snp_ptr[b];
            MKL_INT i = b * 4;

            uint8_t b0 = byte & 0x03;
            uint8_t b1 = (byte >> 2) & 0x03;
            uint8_t b2 = (byte >> 4) & 0x03;
            uint8_t b3 = (byte >> 6) & 0x03;

            if (b0 & 0x02) {
                MKL_INT idx = curr_pos[i]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b0];
            }
            if (b1 & 0x02) {
                MKL_INT idx = curr_pos[i + 1]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b1];
            }
            if (b2 & 0x02) {
                MKL_INT idx = curr_pos[i + 2]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b2];
            }
            if (b3 & 0x02) {
                MKL_INT idx = curr_pos[i + 3]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b3];
            }
        }

        if (tail_base < N) {
            uint8_t last_byte = snp_ptr[full_bytes];
            for (MKL_INT i = tail_base; i < N; ++i) {
                uint8_t bits = (last_byte >> ((i - tail_base) * 2)) & 0x03;
                if (bits & 0x02) {
                    MKL_INT idx = curr_pos[i]++;
                    col_ind[idx] = j;
                    values[idx]  = GENO_LUT[bits];
                }
            }
        }
    }

    // Release mapped pages and scratch array
    munmap(mapped, map_len);
    free(curr_pos);

    *load_time   = cpu_timer_destroy(&timer);
    *out_N       = N;
    *out_M_glob  = M_global;
    *out_M_local = M_local;
    *out_nnz     = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values  = values;

    return 0;
}

int save_dist_mat_bin_split_m(
    const char *file_path, const MKL_INT N,
    const unsigned int seed, const int d,
    const int n_iter, const MKL_INT num_K_nbs,
    const MKL_INT *K_nb, const int rank,
    const int world_size, double *save_time,
    bool print_time
) {
    CPUTimer timer;
    cpu_timer_init(&timer, "Save KNN indices", print_time);

    MKL_INT N_start, N_end;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    MKL_INT N_local = N_end - N_start;
    
    // Header format: N (int32_t), seed (uint32_t), d (int32_t), n_iter (int32_t), num_K_nbs (int32_t)
    size_t header_size = 5 * sizeof(int32_t); // 20 bytes

    // 1. Rank 0 creates/truncates file and writes 32-bit binary header
    if (rank == 0) {
        int fd = open(file_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            perror("Rank 0 failed to create binary output file");
            return 1;
        }

        int32_t N_32          = (int32_t)N;
        uint32_t seed_32      = (uint32_t)seed;
        int32_t d_32          = (int32_t)d;
        int32_t n_iter_32     = (int32_t)n_iter;
        int32_t num_K_nbs_32  = (int32_t)num_K_nbs;

        char header_buf[32];
        char *ptr = header_buf;
        memcpy(ptr, &N_32,         sizeof(int32_t));   ptr += sizeof(int32_t);
        memcpy(ptr, &seed_32,      sizeof(uint32_t));  ptr += sizeof(uint32_t);
        memcpy(ptr, &d_32,         sizeof(int32_t));   ptr += sizeof(int32_t);
        memcpy(ptr, &n_iter_32,    sizeof(int32_t));   ptr += sizeof(int32_t);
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

    // 2. Convert local MKL_INT indices to int32_t buffer for binary output
    size_t total_elements = (size_t)N_local * num_K_nbs;
    int32_t *K_nb_32 = (int32_t *)malloc(total_elements * sizeof(int32_t));
    if (!K_nb_32 && total_elements > 0) {
        fprintf(stderr, "Rank %d failed to allocate int32_t conversion buffer\n", rank);
        return 1;
    }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        K_nb_32[i] = (int32_t)K_nb[i];
    }

    // 3. Open file for parallel writing on all ranks
    int fd = open(file_path, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "Rank %d failed opening file for pwrite\n", rank);
        free(K_nb_32);
        return 1;
    }

    // 4. Compute target file offset and perform offset-based write
    off_t target_offset = (off_t)header_size + ((off_t)N_start * num_K_nbs * sizeof(int32_t));
    size_t total_bytes  = total_elements * sizeof(int32_t);

    size_t bytes_written = 0;
    const char *byte_ptr = (const char *)K_nb_32;

    while (bytes_written < total_bytes) {
        ssize_t ret = pwrite(
            fd, byte_ptr + bytes_written,
            total_bytes - bytes_written,
            target_offset + (off_t)bytes_written
        );

        if (ret <= 0) {
            fprintf(stderr, "Rank %d error writing payload at offset %ld\n", rank, target_offset);
            close(fd);
            free(K_nb_32);
            return 1;
        }
        bytes_written += ret;
    }

    close(fd);
    free(K_nb_32);

    if (rank == 0) {
        printf("Successfully saved distributed K-nearest neighbor indices (int32_t) to %s\n", file_path);
    }

    *save_time = cpu_timer_destroy(&timer);

    return 0;
}

int run_split_m(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, double *load_data_time,
    double *block_power_time, double *knn_time,
    double *save_time, MKL_INT *N_glob_out,
    MKL_INT *M_glob_out, MKL_INT *nnz_out
) {
    MKL_INT N, M_global, M_local, local_nnz;
    MKL_INT *row_ptr;
    MKL_INT *col_ind;
    double  *values;

    int err_data = load_plink_split_m(
        read_prefix, rank, world_size,
        load_data_time, &N, &M_local,
        &M_global, &local_nnz, &row_ptr,
        &col_ind, &values, rank == 0
    );

    if (err_data) {
        if (row_ptr) free(row_ptr);
        if (col_ind) free(col_ind);
        if (values) free(values);
        return err_data;
    }

    MKL_INT N_start, N_end;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    const MKL_INT N_local = N_end - N_start; 
    // Allocate output matrix D_final (N x d)
    
    MKL_INT *K_nb = (MKL_INT*)aligned_alloc_64((size_t)N_local * num_K_nbs * sizeof(MKL_INT));

    calculate_split_m(
        N, M_local, M_global, rank, world_size,
        d, n_iter, num_K_nbs, row_ptr, col_ind,
        values, K_nb, block_power_time,
        knn_time, rank == 0, seed
    );

    int save_err = save_dist_mat_bin_split_m(
        save_path, N, seed, d, n_iter,
        num_K_nbs, K_nb, rank, world_size,
        save_time, rank == 0
    );

    MKL_INT global_nnz = 0;
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);

    // 5. Memory Cleanup
    mkl_free(K_nb);
    free(row_ptr);
    free(col_ind);
    free(values);

    *N_glob_out = N;
    *M_glob_out = M_global;
    *nnz_out = global_nnz;

    return save_err;
}
