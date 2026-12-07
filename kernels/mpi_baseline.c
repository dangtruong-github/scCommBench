#include "kernels.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/**
 * Page-aligns an arbitrary pointer (such as an offset-adjusted mmap slice)
 * and issues a portable POSIX page-cache hint without mutating memory.
 */
static void advise_mmap_range(const void *ptr, size_t bytes, int advice) {
    if (!ptr || bytes == 0) return;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    uintptr_t addr         = (uintptr_t)ptr;
    uintptr_t aligned_addr = addr & ~((uintptr_t)page_size - 1);
    size_t    aligned_len  = bytes + (size_t)(addr - aligned_addr);

    posix_madvise((void *)aligned_addr, aligned_len, advice);
}

/**
 * Queries currently available physical RAM on the local CPU node.
 */
static size_t get_available_ram_bytes(void) {
    long avail_pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size   = sysconf(_SC_PAGESIZE);
    if (avail_pages > 0 && page_size > 0) {
        return (size_t)avail_pages * (size_t)page_size;
    }
    return 4ULL * 1024 * 1024 * 1024; // Conservative 4 GB fallback
}

/**
 * Allocates a large 64-byte aligned buffer, falling back to anonymous mmap
 * if heap allocation fails due to size or fragmentation.
 */
static double *alloc_large_double_buffer(size_t num_elems, bool *used_mmap) {
    *used_mmap = false;
    if (num_elems == 0) return NULL;

    size_t bytes = num_elems * sizeof(double);
    double *ptr  = (double *)aligned_alloc_64(bytes);
    if (ptr) return ptr;

    void *mapped = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) return NULL;

#ifdef POSIX_MADV_SEQUENTIAL
    posix_madvise(mapped, bytes, POSIX_MADV_SEQUENTIAL);
#endif
    *used_mmap = true;
    return (double *)mapped;
}

static void free_large_double_buffer(double *ptr, size_t num_elems, bool used_mmap) {
    if (!ptr) return;
    if (used_mmap) {
        munmap(ptr, num_elems * sizeof(double));
    } else {
        mkl_free(ptr);
    }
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
void block_power_iter_mpi(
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

    // Allocate V (M_local x d) using 64-bit size_t arithmetic + mmap fallback
    const size_t v_elems = (size_t)M_local * (size_t)d;
    bool v_is_mmap = false;
    double *V = alloc_large_double_buffer(v_elems, &v_is_mmap);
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

    free_large_double_buffer(V, v_elems, v_is_mmap);
    mkl_free(Vt_R);
}

/**
 * Computes memory-efficient K-nearest neighbor indices for a row-partitioned slice
 * [N_start, N_end) of D_final (N x d) across MPI ranks.
 * Safe when K_nbs is an mmap-backed output file on disk and scales tile size
 * to per-node available RAM across local MPI ranks.
 */
void knn_extract_mpi(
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

void mpi_baseline(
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

    // Allocate output matrix D_final (N x d) with 64-bit size_t arithmetic
    const size_t d_final_elems = (size_t)N * (size_t)d;
    bool d_final_is_mmap = false;
    double *D_final = alloc_large_double_buffer(d_final_elems, &d_final_is_mmap);

    // 2. Execute Block Power Iteration
    printf("=== Running Block Power Iteration (%d iterations, d=%d) of rank=%d ===\n", n_iter, d, rank);

    cpu_timer_init(&timer, "Block Power Iteration", print_result);
    block_power_iter_mpi(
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
    knn_extract_mpi(N, N_start, N_end, d, num_K_nbs, D_final, K_nb);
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

    free_large_double_buffer(D_final, d_final_elems, d_final_is_mmap);
}
