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
 * Queries currently available physical RAM on the local machine.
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
 * Orthonormalizes V (M x d, Row-Major) in-place via Cholesky QR:
 *   G = V^T * V = R^T * R,  V <- V * R^{-1}
 * Avoids allocating large LAPACK QR workspaces proportional to M.
 */
static void orthonormalize_v(const MKL_INT M, const int d, double *V, double *Vt_R) {
    cblas_dgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        d, d, M,
        1.0, V, d,
        V, d,
        0.0, Vt_R, d
    );

    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    if (info != 0) {
        // Diagonal jitter fallback if V is numerically rank-deficient
        for (int k = 0; k < d; ++k) {
            Vt_R[(size_t)k * d + k] += 1e-12;
        }
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', d, Vt_R, d);
    }

    cblas_dtrsm(
        CblasRowMajor, CblasRight, CblasUpper,
        CblasNoTrans, CblasNonUnit,
        M, d,
        1.0, Vt_R, d,
        V, d
    );
}

/**
 * Block Power Iteration (Subspace Iteration) for Sparse Matrix in CSR format.
 * Compatible with read-only (PROT_READ) and out-of-core mmap-backed CSR arrays.
 */
void block_power_iter_naive(
    MKL_INT N, MKL_INT M, int d, int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values, double *U,
    unsigned int random_state, bool print_time
) {
    if (N <= 0 || d <= 0) return;

    const size_t nd_elems = (size_t)N * (size_t)d;
    if (M <= 0 || !row_ptr) {
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    CPUTimer timer;

    const int64_t base_idx  = (int64_t)row_ptr[0];
    const int64_t total_nnz = (int64_t)row_ptr[N] - base_idx;
    if (total_nnz <= 0) {
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    const size_t csr_bytes = ((size_t)N + 1) * sizeof(MKL_INT) +
                             (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));

    // Advise OS page cache for sequential streaming over mmap-backed CSR arrays
#ifdef POSIX_MADV_SEQUENTIAL
    advise_mmap_range(row_ptr, ((size_t)N + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
    advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
    advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_SEQUENTIAL);
#endif

    // Switch to zero-copy row-tiled CSR streaming if mmap CSR exceeds 50% of free RAM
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
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
#endif
        mkl_sparse_d_create_csr(
            &X_handle,
            SPARSE_INDEX_BASE_ZERO,
            N, M,
            (MKL_INT *)row_ptr,
            (MKL_INT *)(row_ptr + 1),
            (MKL_INT *)col_ind,
            (double *)values
        );
    }

    // Allocate V (M x d) using 64-bit size_t arithmetic + anonymous mmap fallback
    const size_t v_elems = (size_t)M * (size_t)d;
    bool v_is_mmap = false;
    double *V = alloc_large_double_buffer(v_elems, &v_is_mmap);
    double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if (!V || !Vt_R) {
        fprintf(stderr, "Failed to allocate V (%zu bytes)\n", v_elems * sizeof(double));
        if (X_handle) mkl_sparse_destroy(X_handle);
        free_large_double_buffer(V, v_elems, v_is_mmap);
        mkl_free(Vt_R);
        exit(1);
    }

    // Initialize V with standard Gaussian noise (chunked for 32-bit VSL count)
    VSLStreamStatePtr stream;
    vslNewStream(&stream, VSL_BRNG_MT19937, random_state);
    const size_t max_vsl_chunk = 1ULL << 29; // <= 536M elements per VSL call
    for (size_t offset = 0; offset < v_elems; offset += max_vsl_chunk) {
        MKL_INT count = (MKL_INT)((v_elems - offset < max_vsl_chunk) ? (v_elems - offset) : max_vsl_chunk);
        vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, count, V + offset, 0.0, 1.0);
    }
    vslDeleteStream(&stream);

    // Initial orthonormalization via Cholesky QR (eliminates M x d LAPACK QR workspace)
    orthonormalize_v(M, d, V, Vt_R);

    // 4. Block Power Iteration Loop
    for (int iter = 0; iter < n_iter; ++iter) {
        // Step 1: Forward pass U = X @ V (N x d)
        cpu_timer_init(&timer, "Step 1: Forward SpMM", print_time);
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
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
                    b_rows, M,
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

        // Step 2: Backward pass V = X^T @ U (M x d)
        cpu_timer_init(&timer, "Step 2: Backward SpMM", print_time);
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
                    b_rows, M,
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

        // Step 3 & 4: Orthonormalize V in-place via Cholesky QR
        cpu_timer_init(&timer, "Step 3 & 4: Cholesky QR", print_time);
        orthonormalize_v(M, d, V, Vt_R);
        cpu_timer_destroy(&timer);
    }

    // 5. Final subspace projection U = X @ V (N x d)
    cpu_timer_init(&timer, "Step 5: Local Rayleigh-Ritz SpMM", print_time);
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
                b_rows, M,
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

    if (X_handle) {
        mkl_sparse_destroy(X_handle);
    }

    // Evict mmap-backed CSR pages from OS page cache before kNN allocates Dist_block
#ifdef POSIX_MADV_DONTNEED
    advise_mmap_range(row_ptr, ((size_t)N + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
    advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
    advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
#endif

    free_large_double_buffer(V, v_elems, v_is_mmap);
    mkl_free(Vt_R);
}

/**
 * Computes memory-efficient K-nearest neighbor indices for U (N x d) in pure C.
 * Safe when K_nbs is an mmap-backed output file on disk and bounds tile memory
 * against currently available physical RAM.
 */
void knn_extract_naive(
    const MKL_INT N, const int d, const MKL_INT num_K_nbs,
    const double *U, MKL_INT *K_nbs
) {
    if (N <= 0 || num_K_nbs <= 0) return;

    MKL_INT actual_k = (num_K_nbs < N) ? num_K_nbs : N;

    // Advise sequential write pattern in case K_nbs is file-backed mmap
#ifdef POSIX_MADV_SEQUENTIAL
    advise_mmap_range(K_nbs, (size_t)N * (size_t)num_K_nbs * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
#endif

    // 1. Compute squared row norms: sq_norms[i] = sum_k (U[i, k]^2)
    double *sq_norms = (double *)aligned_alloc_64((size_t)N * sizeof(double));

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

    // 2. Dynamically bound TILE_SIZE to <= 25% of available RAM (max 256 rows)
    size_t avail_ram = get_available_ram_bytes();
    size_t budget    = avail_ram / 4;
    size_t row_bytes = (size_t)N * sizeof(double);
    MKL_INT max_tile = (MKL_INT)(budget / (row_bytes > 0 ? row_bytes : 1));
    if (max_tile < 1) max_tile = 1;
    if (max_tile > 256) max_tile = 256;

    const MKL_INT TILE_SIZE = (N < max_tile) ? N : max_tile;
    double *Dist_block = (double *)aligned_alloc_64((size_t)TILE_SIZE * (size_t)N * sizeof(double));

    for (MKL_INT block_start = 0; block_start < N; block_start += TILE_SIZE) {
        MKL_INT B_curr = (TILE_SIZE < N - block_start) ? TILE_SIZE : (N - block_start);
        const double *U_block = U + (size_t)block_start * (size_t)d;

        // Compute sub-matrix Gram products G_block (B_curr x N) = U_block * U^T
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    B_curr, N, d,
                    1.0, U_block, d,
                    U, d,
                    0.0, Dist_block, N);

        // 3. Extract Top-K Nearest Neighbors per row using thread-local max-heaps
        #pragma omp parallel
        {
            DistPair *heap = (DistPair *)malloc((size_t)actual_k * sizeof(DistPair));

            #pragma omp for schedule(dynamic)
            for (MKL_INT r = 0; r < B_curr; ++r) {
                MKL_INT i = block_start + r;
                const double *G_row = Dist_block + (size_t)r * (size_t)N;
                double sq_norm_i = sq_norms[i];
                MKL_INT *out_row = K_nbs + (size_t)i * (size_t)num_K_nbs;

                MKL_INT heap_size = 0;

                for (MKL_INT j = 0; j < N; ++j) {
                    double d_sq = (j == i) ? 0.0 : (sq_norm_i + sq_norms[j] - 2.0 * G_row[j]);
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

                // Extract sorted indices from heap into output (nearest first)
                MKL_INT current_heap_size = actual_k;
                for (MKL_INT k = actual_k - 1; k >= 0; --k) {
                    out_row[k] = heap[0].index;
                    heap[0] = heap[current_heap_size - 1];
                    current_heap_size--;
                    if (current_heap_size > 0) {
                        heapify_down(heap, current_heap_size, 0);
                    }
                }

                // Fill padding if num_K_nbs > N
                for (MKL_INT k = actual_k; k < num_K_nbs; ++k) {
                    out_row[k] = -1;
                }
            }

            free(heap);
        }

        // Flush/release completed output rows if K_nbs is mmap-backed
#ifdef POSIX_MADV_DONTNEED
        advise_mmap_range(
            K_nbs + (size_t)block_start * (size_t)num_K_nbs,
            (size_t)B_curr * (size_t)num_K_nbs * sizeof(MKL_INT),
            POSIX_MADV_DONTNEED
        );
#endif
    }

    mkl_free(Dist_block);
    mkl_free(sq_norms);
}

void naive_seq_lib_baseline(
    const MKL_INT N, const MKL_INT M_local,
    const MKL_INT M_global, const int rank,
    const int world_size, const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    MKL_INT *K_nb, double *block_power_time, double *knn_time,
    bool print_result, const unsigned int seed
) {
    printf("M_global=%lld, rank=%d, world_size=%d\n", (long long)M_global, rank, world_size);

    if (world_size > 1) {
        printf("This only works for np=1\n");
        exit(1);
    }

    CPUTimer timer;
    const size_t u_elems = (size_t)N * (size_t)d;
    bool u_is_mmap = false;
    double *U = alloc_large_double_buffer(u_elems, &u_is_mmap);

    // 1. Execute Block Power Iteration and obtain projected embedding U (N x d)
    cpu_timer_init(&timer, "Block Power Iteration", print_result);
    block_power_iter_naive(
        N, M_local, d, n_iter, row_ptr,
        col_ind, values, U, seed, print_result
    );
    *block_power_time = cpu_timer_destroy(&timer);

    // 2. Compute K-Nearest Neighbors directly from U
    cpu_timer_init(&timer, "KNN", print_result);
    knn_extract_naive(N, d, num_K_nbs, U, K_nb);
    *knn_time = cpu_timer_destroy(&timer);

    // 3. Print Results Summary
    if (K_nb && N > 0 && num_K_nbs > 0) {
        MKL_INT max_r = (N < 5) ? N : 5;
        MKL_INT max_c = (num_K_nbs < 5) ? num_K_nbs : 5;
        printf("Top %lldx%lld Submatrix of K neighbor indices:\n", (long long)max_r, (long long)max_c);
        for (MKL_INT i = 0; i < max_r; ++i) {
            printf("Row %lld: [", (long long)i);
            for (MKL_INT j = 0; j < max_c; ++j) {
                printf("%lld%s", (long long)K_nb[(size_t)i * (size_t)num_K_nbs + j], (j == max_c - 1) ? "" : ", ");
            }
            printf("]\n");
        }
    }

    free_large_double_buffer(U, u_elems, u_is_mmap);
}
