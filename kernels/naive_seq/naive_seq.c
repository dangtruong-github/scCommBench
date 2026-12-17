#define _XOPEN_SOURCE 700

#include "../kernels.h"
#include "utils.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int load_plink_naive_seq(
    const char *prefix, const char *log_dir,
    double *load_time, MKL_INT *out_N,
    MKL_INT *out_M, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time naive_seq)");

    char path_buf[512];

    // --- STEP 1: Parse global N and M ---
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

    // --- STEP 2: Open .bed, Validate Header & Size, and Select RAM vs mmap ---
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

    // Verify file bounds before pread/mmap so a truncated .bed cannot trigger SIGBUS
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < file_req_size) {
        close(fd);
        cpu_timer_destroy(&timer);
        return -5;
    }

    const size_t avail_ram        = get_available_ram_bytes();
    const size_t row_counts_bytes = (size_t)N * sizeof(MKL_INT);

    if (avail_ram > 0 && row_counts_bytes > avail_ram) {
        fprintf(stderr, "row_counts (%zu bytes) exceeds available RAM (%zu bytes)\n",
                row_counts_bytes, avail_ram);
        close(fd);
        cpu_timer_destroy(&timer);
        return -4;
    }

    const size_t safe_ram_budget = (avail_ram > row_counts_bytes)
        ? (size_t)((double)(avail_ram - row_counts_bytes) * 0.75)
        : 0;

    unsigned char       *heap_buf = NULL;
    void                *mapped   = MAP_FAILED;
    const size_t         map_len  = (size_t)file_req_size;
    const unsigned char *raw_buf  = NULL;
    int                  use_ram  = (safe_ram_budget > 0 && total_bytes <= safe_ram_budget);

    if (use_ram) {
        heap_buf = (unsigned char *)malloc(total_bytes);
        if (heap_buf) {
            size_t total_read = 0;
            while (total_read < total_bytes) {
                ssize_t r = pread(
                    fd, heap_buf + total_read,
                    total_bytes - total_read,
                    (off_t)3 + (off_t)total_read
                );
                if (r <= 0) {
                    free(heap_buf);
                    heap_buf = NULL;
                    use_ram  = 0;
                    break;
                }
                total_read += (size_t)r;
            }
            raw_buf = heap_buf;
        } else {
            use_ram = 0;
        }
    }

    if (!use_ram) {
        // Offset 0 is always page-aligned; skip the 3-byte magic header via pointer arithmetic
        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            close(fd);
            cpu_timer_destroy(&timer);
            return -4;
        }
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
        raw_buf = (const unsigned char *)mapped + 3;
    }
    close(fd);

    // --- STEP 3: Build CSR Matrix ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N, sizeof(MKL_INT));
    if (!row_counts) {
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return -4;
    }

    const MKL_INT full_bytes = N / 4;
    const MKL_INT tail_base  = full_bytes * 4;
    MKL_INT       total_nnz  = 0;

    // Pass 1: Count non-zeros per sample row (4 samples unpacked per byte)
    for (MKL_INT j = 0; j < M; ++j) {
        const unsigned char *snp_ptr = raw_buf + (size_t)j * bytes_per_snp;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            uint8_t byte = snp_ptr[b];
            MKL_INT i    = b * 4;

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
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "02a_load_plink_pass1_nnz", step_dt);

    // Check available RAM before allocating CSR arrays + scratch cursor
    cpu_timer_init(&step_timer, "Load Pass 2 CSR");
    const size_t nnz_alloc_elems = (total_nnz > 0) ? (size_t)total_nnz : 1;
    const size_t csr_alloc_bytes =
        ((size_t)N + 1) * sizeof(MKL_INT) +
        nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double)) +
        (size_t)N * sizeof(MKL_INT);

    size_t cur_avail_ram = get_available_ram_bytes();

    // If holding heap_buf leaves too little RAM for CSR, drop cache & fallback to mmap
    if (heap_buf && cur_avail_ram > 0 && csr_alloc_bytes > cur_avail_ram) {
        free(heap_buf);
        heap_buf = NULL;
        use_ram  = 0;

        int fd2 = open(path_buf, O_RDONLY);
        if (fd2 < 0) {
            free(row_counts);
            cpu_timer_destroy(&step_timer);
            cpu_timer_destroy(&timer);
            return -2;
        }

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd2, 0);
        close(fd2);
        if (mapped == MAP_FAILED) {
            free(row_counts);
            cpu_timer_destroy(&step_timer);
            cpu_timer_destroy(&timer);
            return -4;
        }

#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
        raw_buf = (const unsigned char *)mapped + 3;

        cur_avail_ram = get_available_ram_bytes();
    }

    if (cur_avail_ram > 0 && csr_alloc_bytes > cur_avail_ram) {
        fprintf(stderr, "CSR allocation (%zu bytes) exceeds available RAM (%zu bytes)\n",
                csr_alloc_bytes, cur_avail_ram);
        free(row_counts);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return -4;
    }

    // Allocate output CSR arrays
    MKL_INT *row_ptr  = (MKL_INT *)malloc(((size_t)N + 1) * sizeof(MKL_INT));
    MKL_INT *col_ind  = (MKL_INT *)malloc(nnz_alloc_elems * sizeof(MKL_INT));
    double  *values   = (double *)malloc(nnz_alloc_elems * sizeof(double));
    MKL_INT *curr_pos = (MKL_INT *)malloc((size_t)N * sizeof(MKL_INT));

    if (!row_ptr || !col_ind || !values || !curr_pos) {
        free(row_counts);
        free(row_ptr);
        free(col_ind);
        free(values);
        free(curr_pos);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return -4;
    }

    row_ptr[0] = 0;
    for (MKL_INT i = 0; i < N; ++i) {
        row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        curr_pos[i]    = row_ptr[i];
    }
    free(row_counts);

    if (!use_ram && mapped != MAP_FAILED) {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    }

    // Pass 2: Populate column indices [0 .. M - 1] and values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT j = 0; j < M; ++j) {
        const unsigned char *snp_ptr = raw_buf + (size_t)j * bytes_per_snp;

        for (MKL_INT b = 0; b < full_bytes; ++b) {
            uint8_t byte = snp_ptr[b];
            MKL_INT i    = b * 4;

            uint8_t b0 = byte & 0x03;
            uint8_t b1 = (byte >> 2) & 0x03;
            uint8_t b2 = (byte >> 4) & 0x03;
            uint8_t b3 = (byte >> 6) & 0x03;

            if (b0 & 0x02) {
                MKL_INT idx  = curr_pos[i]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b0];
            }
            if (b1 & 0x02) {
                MKL_INT idx  = curr_pos[i + 1]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b1];
            }
            if (b2 & 0x02) {
                MKL_INT idx  = curr_pos[i + 2]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b2];
            }
            if (b3 & 0x02) {
                MKL_INT idx  = curr_pos[i + 3]++;
                col_ind[idx] = j;
                values[idx]  = GENO_LUT[b3];
            }
        }

        if (tail_base < N) {
            uint8_t last_byte = snp_ptr[full_bytes];
            for (MKL_INT i = tail_base; i < N; ++i) {
                uint8_t bits = (last_byte >> ((i - tail_base) * 2)) & 0x03;
                if (bits & 0x02) {
                    MKL_INT idx  = curr_pos[i]++;
                    col_ind[idx] = j;
                    values[idx]  = GENO_LUT[bits];
                }
            }
        }
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "02b_load_plink_pass2_csr", step_dt);

    mem_tracker_log(0, log_dir, "02_load_plink_before_munmap");
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, map_len);
    free(curr_pos);

    *load_time   = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "02_load_plink_total", *load_time);

    *out_N       = N;
    *out_M       = M;
    *out_nnz     = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values  = values;

    return 0;
}


/**
 * Orthonormalizes V (M x d, Row-Major) in-place via Cholesky QR:
 *   G = V^T * V = R^T * R,  V <- V * R^{-1}
 * Avoids allocating large LAPACK QR workspaces proportional to M.
 */
static void orthonormalize_v(const MKL_INT M, const int d, double *V, double *Vt_R) {
    if (M <= 0 || d <= 0) return;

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
    const MKL_INT N, const MKL_INT M, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U,
    unsigned int random_state
) {
    if (N <= 0 || d <= 0) return;

    const size_t nd_elems = (size_t)N * (size_t)d;
    if (M <= 0 || !row_ptr) {
        memset(U, 0, nd_elems * sizeof(double));
        return;
    }

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    cpu_timer_init(&timer, "Power Init V");

    const int64_t base_idx  = (int64_t)row_ptr[0];
    const int64_t total_nnz = (int64_t)row_ptr[N] - base_idx;
    if (total_nnz <= 0) {
        cpu_timer_destroy(&timer);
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
    const size_t  avail_ram   = get_available_ram_bytes();
    const bool    out_of_core = (avail_ram > 0) && (csr_bytes > avail_ram / 2);
    const MKL_INT row_tile    = out_of_core ? ((N < 32768) ? N : 32768) : N;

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

    // Check available RAM before allocating V (M x d) and Vt_R (d x d)
    const size_t v_elems       = (size_t)M * (size_t)d;
    const size_t v_total_bytes = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram = get_available_ram_bytes();
    if (cur_avail_ram > 0 && v_total_bytes > cur_avail_ram) {
        fprintf(stderr, "V + Vt_R (%zu bytes) exceeds available RAM (%zu bytes)\n",
                v_total_bytes, cur_avail_ram);
        if (X_handle) mkl_sparse_destroy(X_handle);
        exit(1);
    }

    // Allocate V (M x d) on 64-byte aligned heap
    double *V    = (double *)aligned_alloc_64(v_elems * sizeof(double));
    double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if (!V || !Vt_R) {
        fprintf(stderr, "Failed to allocate V (%zu bytes)\n", v_elems * sizeof(double));
        if (X_handle) mkl_sparse_destroy(X_handle);
        if (V)    mkl_free(V);
        if (Vt_R) mkl_free(Vt_R);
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

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(0, log_dir, "03b_power_init_V");
    time_tracker_log(0, log_dir, "03b_power_init_V", dt);

    // 4. Block Power Iteration Loop
    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "Power Iteration");

        // Step 1: Forward pass U = X @ V (N x d)
        cpu_timer_init(&timer, "Step 1: Forward SpMM");
        if (!out_of_core) {
            mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, X_handle, descr,
                            SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d);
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
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(0, log_dir, "04a_power_forward_spmm", iter, dt);

        // Step 2: Backward pass V = X^T @ U (M x d)
        cpu_timer_init(&timer, "Step 2: Backward SpMM");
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
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(0, log_dir, "04c_power_backward_spmm", iter, dt);

        // Step 3 & 4: Orthonormalize V in-place via Cholesky QR
        cpu_timer_init(&timer, "Step 3 & 4: Cholesky QR");
        orthonormalize_v(M, d, V, Vt_R);
        dt = cpu_timer_destroy(&timer);
        time_tracker_log_iter(0, log_dir, "04e_power_cholesky_qr", iter, dt);

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(0, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(0, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    // 5. Final subspace projection U = X @ V (N x d)
    cpu_timer_init(&timer, "Step 5: Local Rayleigh-Ritz SpMM");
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
    dt = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "04f_power_rayleigh_ritz_spmm", dt);

    if (X_handle) {
        mkl_sparse_destroy(X_handle);
    }

    // Evict mmap-backed CSR pages from OS page cache before kNN allocates Dist_block
#ifdef POSIX_MADV_DONTNEED
    advise_mmap_range(row_ptr, ((size_t)N + 1) * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
    advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_DONTNEED);
    advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_DONTNEED);
#endif

    mem_tracker_log(0, log_dir, "04b_power_before_free");
    mkl_free(V);
    mkl_free(Vt_R);
}

/**
 * Computes memory-efficient K-nearest neighbor indices for U (N x d) in pure C.
 * Safe when K_nbs is an mmap-backed output file on disk and bounds tile memory
 * against currently available physical RAM.
 */
void knn_extract_naive(
    const MKL_INT N, const int d, const MKL_INT num_K_nbs,
    const char *log_dir, const double *U, MKL_INT *K_nbs
) {
    if (N <= 0 || num_K_nbs <= 0) return;

    const MKL_INT actual_k = (num_K_nbs < N) ? num_K_nbs : N;
    CPUTimer timer;
    double   dt = 0.0;

    // Advise sequential write pattern in case K_nbs is file-backed mmap
    if (K_nbs) {
#ifdef POSIX_MADV_SEQUENTIAL
        advise_mmap_range(K_nbs, (size_t)N * (size_t)num_K_nbs * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
#endif
    }

    // 1. Check available RAM and compute squared row norms: sq_norms[i] = sum_k (U[i, k]^2)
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

    // 2. Dynamically bound TILE_SIZE to <= 25% of available RAM (max 256 rows)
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

        // Compute sub-matrix Gram products G_block (B_curr x N) = U_block * U^T
        cpu_timer_init(&timer, "kNN dgemm");
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    B_curr, N, d,
                    1.0, U_block, d,
                    U, d,
                    0.0, Dist_block, N);
        dgemm_sec += cpu_timer_destroy(&timer);

        // 3. Extract Top-K Nearest Neighbors per row using thread-local max-heaps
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
                MKL_INT *out_row = K_nbs + (size_t)i * (size_t)num_K_nbs;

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

                // Extract sorted indices from heap into output (nearest first)
                MKL_INT current_heap_size = actual_k;
                for (MKL_INT k = actual_k - 1; k >= 0; --k) {
                    out_row[k] = heap[0].index;
                    heap[0]    = heap[current_heap_size - 1];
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
        if (K_nbs) {
#ifdef POSIX_MADV_DONTNEED
            advise_mmap_range(
                K_nbs + (size_t)block_start * (size_t)num_K_nbs,
                (size_t)B_curr * (size_t)num_K_nbs * sizeof(MKL_INT),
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

void calculate_naive_seq(
    const MKL_INT N, const MKL_INT M, const int d,
    const int n_iter, const MKL_INT num_K_nbs,
    const MKL_INT *row_ptr, const MKL_INT *col_ind,
    const double *values, const char *log_dir,
    MKL_INT *K_nb, double *block_power_time,
    double *knn_time, const unsigned int seed
) {
    CPUTimer timer, stage_timer;
    double   stage_dt = 0.0;

    cpu_timer_init(&stage_timer, "Alloc U");
    const size_t u_bytes = (N > 0 && d > 0) ? ((size_t)N * (size_t)d * sizeof(double)) : 0;
    if (u_bytes > 0) {
        const size_t avail_ram = get_available_ram_bytes();
        if (avail_ram > 0 && u_bytes > avail_ram) {
            fprintf(stderr, "U (%zu bytes) exceeds available RAM (%zu bytes)\n",
                    u_bytes, avail_ram);
            exit(1);
        }
    }

    double *U = (u_bytes > 0) ? (double *)aligned_alloc_64(u_bytes) : NULL;
    if (u_bytes > 0 && !U) {
        fprintf(stderr, "Failed to allocate U (%zu bytes)\n", u_bytes);
        exit(1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(0, log_dir, "03a_calc_U_alloc");
    time_tracker_log(0, log_dir, "03a_calc_U_alloc", stage_dt);

    // 1. Execute Block Power Iteration and obtain projected embedding U (N x d)
    cpu_timer_init(&timer, "Block Power Iteration");
    block_power_iter_naive(
        N, M, d, n_iter, row_ptr, col_ind,
        values, log_dir, U, seed
    );
    *block_power_time = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "04_block_power_total", *block_power_time);

    // 2. Compute K-Nearest Neighbors directly from U
    cpu_timer_init(&timer, "KNN");
    knn_extract_naive(N, d, num_K_nbs, log_dir, U, K_nb);
    *knn_time = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "05_knn_total", *knn_time);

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

    if (U) mkl_free(U);
}

int save_dist_mat_bin_naive_seq(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    double *save_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Save KNN indices");

    // Header format: N (int32_t), seed (uint32_t), d (int32_t), n_iter (int32_t), num_K_nbs (int32_t)
    const size_t header_size = 5 * sizeof(int32_t); // 20 bytes

    cpu_timer_init(&step_timer, "Save Header");
    int fd = open(file_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        perror("Failed to create binary output file");
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return 1;
    }

    // 1. Write 20-byte binary header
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
        cpu_timer_destroy(&step_timer);
        cpu_timer_destroy(&timer);
        return 1;
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "08a_save_header", step_dt);

    // 2. Convert MKL_INT indices to int32_t buffer and write sequentially
    cpu_timer_init(&step_timer, "Save Convert Write");
    const size_t total_elements = (N > 0 && num_K_nbs > 0) ? ((size_t)N * (size_t)num_K_nbs) : 0;
    if (total_elements > 0) {
        const size_t total_bytes = total_elements * sizeof(int32_t);
        const size_t avail_ram   = get_available_ram_bytes();
        if (avail_ram > 0 && total_bytes > avail_ram) {
            fprintf(stderr, "int32_t output buffer (%zu bytes) exceeds available RAM (%zu bytes)\n",
                    total_bytes, avail_ram);
            close(fd);
            cpu_timer_destroy(&step_timer);
            cpu_timer_destroy(&timer);
            return 1;
        }

        int32_t *K_nb_32 = (int32_t *)malloc(total_bytes);
        if (!K_nb_32) {
            fprintf(stderr, "Failed to allocate int32_t conversion buffer\n");
            close(fd);
            cpu_timer_destroy(&step_timer);
            cpu_timer_destroy(&timer);
            return 1;
        }

        for (size_t i = 0; i < total_elements; ++i) {
            K_nb_32[i] = (int32_t)K_nb[i];
        }

        size_t bytes_written = 0;
        const char *byte_ptr = (const char *)K_nb_32;

        while (bytes_written < total_bytes) {
            ssize_t ret = write(
                fd, byte_ptr + bytes_written,
                total_bytes - bytes_written
            );
            if (ret <= 0) {
                perror("Error writing payload");
                free(K_nb_32);
                close(fd);
                cpu_timer_destroy(&step_timer);
                cpu_timer_destroy(&timer);
                return 1;
            }
            bytes_written += (size_t)ret;
        }

        mem_tracker_log(0, log_dir, "08_save_bin_with_int32_buf");
        free(K_nb_32);
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(0, log_dir, "08b_save_convert_write", step_dt);

    close(fd);

    printf("Successfully saved K-nearest neighbor indices (int32_t) to %s\n", file_path);
    *save_time = cpu_timer_destroy(&timer);
    time_tracker_log(0, log_dir, "08_save_bin_total", *save_time);

    return 0;
}

int run_naive_seq(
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

    CPUTimer stage_timer;
    double   stage_dt = 0.0;

    mem_tracker_log(rank, log_dir, "01_start");
    time_tracker_init(rank, log_dir);

    MKL_INT  N = 0, M = 0, nnz = 0;
    MKL_INT *row_ptr = NULL;
    MKL_INT *col_ind = NULL;
    double  *values  = NULL;

    int err_data = load_plink_naive_seq(
        read_prefix, log_dir, load_data_time,
        &N, &M, &nnz, &row_ptr, &col_ind, &values
    );

    mem_tracker_log(rank, log_dir, "03_after_load_plink");

    if (err_data) {
        if (row_ptr) free(row_ptr);
        if (col_ind) free(col_ind);
        if (values)  free(values);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        return err_data;
    }

    // Check available RAM and allocate output neighbor index buffer K_nb (N x num_K_nbs)
    cpu_timer_init(&stage_timer, "Alloc K_nb");
    const size_t k_nb_bytes = (N > 0 && num_K_nbs > 0)
        ? ((size_t)N * (size_t)num_K_nbs * sizeof(MKL_INT))
        : 0;
    if (k_nb_bytes > 0) {
        const size_t avail_ram = get_available_ram_bytes();
        if (avail_ram > 0 && k_nb_bytes > avail_ram) {
            fprintf(stderr, "K_nb (%zu bytes) exceeds available RAM (%zu bytes)\n",
                    k_nb_bytes, avail_ram);
            free(row_ptr);
            free(col_ind);
            free(values);
            cpu_timer_destroy(&stage_timer);
            mem_tracker_finish(rank, log_dir, world_size);
            time_tracker_finish(rank, log_dir, world_size);
            exit(1);
        }
    }

    MKL_INT *K_nb = (k_nb_bytes > 0) ? (MKL_INT *)aligned_alloc_64(k_nb_bytes) : NULL;
    if (k_nb_bytes > 0 && !K_nb) {
        fprintf(stderr, "Failed to allocate K_nb (%zu bytes)\n", k_nb_bytes);
        free(row_ptr);
        free(col_ind);
        free(values);
        cpu_timer_destroy(&stage_timer);
        mem_tracker_finish(rank, log_dir, world_size);
        time_tracker_finish(rank, log_dir, world_size);
        exit(1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "03a_alloc_K_nb");
    time_tracker_log(rank, log_dir, "03a_alloc_K_nb", stage_dt);

    calculate_naive_seq(
        N, M, d, n_iter, num_K_nbs, row_ptr,
        col_ind, values, log_dir, K_nb,
        block_power_time, knn_time, seed
    );

    mem_tracker_log(rank, log_dir, "07_after_calculate_naive_seq");

    int save_err = save_dist_mat_bin_naive_seq(
        save_path, log_dir, N, seed, d,
        n_iter, num_K_nbs, K_nb, save_time
    );

    // 5. Memory Cleanup
    if (K_nb)    mkl_free(K_nb);
    if (row_ptr) free(row_ptr);
    if (col_ind) free(col_ind);
    if (values)  free(values);

    *N_glob_out = N;
    *M_glob_out = M;
    *nnz_out    = nnz;

    mem_tracker_finish(rank, log_dir, world_size);
    time_tracker_finish(rank, log_dir, world_size);
    return save_err;
}