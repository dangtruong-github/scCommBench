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

#ifndef DEBUG_POWER_ITER
#define DEBUG_POWER_ITER 1
#endif

// Set to 0 if per-tile logs are too noisy (errors/non-zero statuses still print)
#ifndef DEBUG_POWER_ITER_TILES
#define DEBUG_POWER_ITER_TILES 1
#endif

#if DEBUG_POWER_ITER
#define BPI_DBG(rank, t0, iter, msg)                                           \
    do {                                                                       \
        fprintf(stderr, "[t=%8.3fs][Rank %d][iter %d] %s\n",                   \
                MPI_Wtime() - (t0), (rank), (iter), (msg));                    \
        fflush(stderr);                                                        \
    } while (0)

#define BPI_DBGF(rank, t0, iter, fmt, ...)                                     \
    do {                                                                       \
        fprintf(stderr, "[t=%8.3fs][Rank %d][iter %d] " fmt "\n",              \
                MPI_Wtime() - (t0), (rank), (iter), __VA_ARGS__);              \
        fflush(stderr);                                                        \
    } while (0)

#define BPI_BARRIER(rank, t0, iter, tag)                                       \
    do {                                                                       \
        BPI_DBGF((rank), (t0), (iter), "ENTER barrier <%s>", (tag));           \
        MPI_Barrier(MPI_COMM_WORLD);                                           \
        BPI_DBGF((rank), (t0), (iter), "EXIT  barrier <%s>", (tag));           \
    } while (0)

#define BPI_CHECK_MKL(rank, t0, iter, status, label)                           \
    do {                                                                       \
        if ((status) != SPARSE_STATUS_SUCCESS) {                               \
            fprintf(stderr,                                                    \
                    "[t=%8.3fs][Rank %d][iter %d] MKL ERROR in %s: status=%d\n",\
                    MPI_Wtime() - (t0), (rank), (iter), (label), (int)(status));\
            fflush(stderr);                                                    \
        }                                                                      \
    } while (0)
#else
#define BPI_DBG(rank, t0, iter, msg)                do { } while (0)
#define BPI_DBGF(rank, t0, iter, fmt, ...)          do { } while (0)
#define BPI_BARRIER(rank, t0, iter, tag)            do { } while (0)
#define BPI_CHECK_MKL(rank, t0, iter, status, label) do { (void)(status); } while (0)
#endif

#if DEBUG_POWER_ITER && DEBUG_POWER_ITER_TILES
#define BPI_TILE_DBGF(rank, t0, iter, fmt, ...) \
    BPI_DBGF((rank), (t0), (iter), fmt, __VA_ARGS__)
#else
#define BPI_TILE_DBGF(rank, t0, iter, fmt, ...) do { } while (0)
#endif
static int bpi_get_local_ranks(MPI_Comm comm, int world_size) {
    int fallback = get_local_node_ranks();
    if (fallback < 1) fallback = 1;

    char name[MPI_MAX_PROCESSOR_NAME];
    memset(name, 0, sizeof(name));
    int name_len = 0;
    if (MPI_Get_processor_name(name, &name_len) != MPI_SUCCESS) {
        return fallback;
    }
    name[MPI_MAX_PROCESSOR_NAME - 1] = '\0';

    char *all_names = (char *)malloc((size_t)world_size * (size_t)MPI_MAX_PROCESSOR_NAME);
    if (!all_names) {
        return fallback;
    }

    int count = 0;
    if (MPI_Allgather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                      all_names, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, comm) == MPI_SUCCESS) {
        for (int r = 0; r < world_size; ++r) {
            const char *other = all_names + (size_t)r * (size_t)MPI_MAX_PROCESSOR_NAME;
            if (strncmp(name, other, MPI_MAX_PROCESSOR_NAME) == 0) {
                ++count;
            }
        }
    }
    free(all_names);

    return (count > fallback) ? count : fallback;
}

static void bpi_rebase_tile_row_ptr(
    const int rank,
    const char *tag,
    const MKL_INT *row_ptr,
    const MKL_INT r0,
    const MKL_INT r1,
    const int64_t base_idx,
    const int64_t cur_start,
    const int64_t cur_nnz,
    MKL_INT *tile_row_ptr
) {
    const MKL_INT b_rows  = r1 - r0;
    const int64_t cur_end = (int64_t)row_ptr[r1];

    if (cur_start < base_idx || cur_nnz < 0 || cur_nnz > 2147483647LL) {
        fprintf(stderr,
                "[Rank %d] %s invalid tile [%lld,%lld) bounds: base_idx=%lld start=%lld end=%lld nnz=%lld\n",
                rank, tag, (long long)r0, (long long)r1,
                (long long)base_idx, (long long)cur_start,
                (long long)cur_end, (long long)cur_nnz);
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    tile_row_ptr[0] = 0;
    for (MKL_INT i = 0; i < b_rows; ++i) {
        const int64_t rs = (int64_t)row_ptr[r0 + i];
        const int64_t re = (int64_t)row_ptr[r0 + i + 1];
        if (re < rs || rs < cur_start || re > cur_end) {
            fprintf(stderr,
                    "[Rank %d] %s corrupt row_ptr at row=%lld in tile [%lld,%lld): "
                    "rs=%lld re=%lld tile=[%lld,%lld]\n",
                    rank, tag, (long long)(r0 + i), (long long)r0, (long long)r1,
                    (long long)rs, (long long)re,
                    (long long)cur_start, (long long)cur_end);
            fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
        tile_row_ptr[i + 1] = (MKL_INT)(re - cur_start);
    }
}

#if DEBUG_POWER_ITER
static void bpi_check_tile_cols(
    const int rank,
    const char *tag,
    const MKL_INT N,
    const MKL_INT r0,
    const MKL_INT r1,
    const MKL_INT *col_slice,
    const int64_t cur_nnz
) {
    for (int64_t k = 0; k < cur_nnz; ++k) {
        const MKL_INT c = col_slice[k];
        if (c < 0 || c >= N) {
            fprintf(stderr,
                    "[Rank %d] %s out-of-range col_ind=%lld (N=%lld) at tile [%lld,%lld) offset=%lld\n",
                    rank, tag, (long long)c, (long long)N,
                    (long long)r0, (long long)r1, (long long)k);
            fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }
}
#endif

#ifdef POSIX_MADV_DONTNEED
static void bpi_advise_dontneed_interior(const void *ptr, const size_t len) {
    if (!ptr || len == 0) return;

    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    const uintptr_t page = (uintptr_t)ps;
    if ((page & (page - 1u)) != 0) return;

    const uintptr_t addr = (uintptr_t)ptr;
    if (len > UINTPTR_MAX - addr || addr > UINTPTR_MAX - (page - 1u)) return;

    const uintptr_t end           = addr + len;
    const uintptr_t aligned_start = (addr + page - 1u) & ~(page - 1u);
    const uintptr_t aligned_end   = end & ~(page - 1u);
    if (aligned_end > aligned_start) {
        advise_mmap_range((const void *)aligned_start,
                          (size_t)(aligned_end - aligned_start),
                          POSIX_MADV_DONTNEED);
    }
}
#endif

void block_power_iter_split_m_tp(
    const MKL_INT N, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U,
    unsigned int random_state
) {
    if (N <= 0 || d <= 0) return;

    int rank = 0;
    int world_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Count ranks sharing the same physical hostname (collective across all ranks)
    const int local_ranks = bpi_get_local_ranks(MPI_COMM_WORLD, world_size);

#if DEBUG_POWER_ITER
    const double dbg_t0 = MPI_Wtime();
    BPI_DBGF(rank, dbg_t0, -1,
             "START world_size=%d N=%lld M_local=%lld d=%d n_iter=%d row_ptr=%s",
             world_size, (long long)N, (long long)M_local, d, n_iter,
             row_ptr ? "non-null" : "NULL");

    // Catch silent 32-bit int overflow passed to MPI_Allreduce(..., N * d, ...)
    const int64_t nd_count = (int64_t)N * (int64_t)d;
    if (nd_count > 2147483647LL) {
        BPI_DBGF(rank, dbg_t0, -1,
                 "WARNING: N*d=%lld exceeds 32-bit MPI count limit (INT_MAX)",
                 (long long)nd_count);
    }
#else
    const double dbg_t0 = 0.0;
    (void)dbg_t0;
#endif

    CPUTimer timer, iter_timer;
    double   dt = 0.0;

    // Handle empty column partitions cleanly without breaking MPI collectives
    if (M_local <= 0 || !row_ptr) {
        BPI_DBG(rank, dbg_t0, -1, "Branch: EMPTY partition");

        cpu_timer_init(&timer, "Power Init V (empty)");
        double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
        if (!Vt_R) {
            fprintf(stderr, "[Rank %d] Failed to allocate Vt_R (%zu bytes)\n",
                    rank, (size_t)d * (size_t)d * sizeof(double));
            fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }

        BPI_DBG(rank, dbg_t0, -1, "EMPTY ENTER orthonormalize_distributed_v (03b)");
        orthonormalize_distributed_v(0, d, NULL, Vt_R);
        BPI_DBG(rank, dbg_t0, -1, "EMPTY EXIT  orthonormalize_distributed_v (03b)");

        dt = cpu_timer_destroy(&timer);
        mem_tracker_log(rank, log_dir, "03b_power_init_V");
        time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

        // Matched unconditionally with non-empty branch below
        BPI_BARRIER(rank, dbg_t0, -1, "after_03b_init_V");

        for (int iter = 0; iter < n_iter; ++iter) {
            cpu_timer_init(&iter_timer, "Power Iteration (empty)");
            BPI_BARRIER(rank, dbg_t0, iter, "before_04a_forward_spmm");

            cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
            BPI_DBG(rank, dbg_t0, iter, "EMPTY 04a memset U");
            memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

            BPI_BARRIER(rank, dbg_t0, iter, "after_04a_before_04b_allreduce");

            cpu_timer_init(&timer, "Step 1b: AllReduce Forward Pass");
            BPI_DBG(rank, dbg_t0, iter, "EMPTY ENTER 04b MPI_Allreduce");
            MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            BPI_DBG(rank, dbg_t0, iter, "EMPTY EXIT  04b MPI_Allreduce");
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(rank, log_dir, "04b_power_forward_allreduce", iter, dt);

            BPI_BARRIER(rank, dbg_t0, iter, "after_04b_before_04c_backward_spmm");

            BPI_DBG(rank, dbg_t0, iter, "EMPTY 04c skip (0.0s)");
            time_tracker_log_iter(rank, log_dir, "04c_power_backward_spmm", iter, 0.0);

            BPI_BARRIER(rank, dbg_t0, iter, "after_04c_before_04d_cholesky_qr");

            cpu_timer_init(&timer, "Step 3 & 4: Distributed Cholesky QR");
            BPI_DBG(rank, dbg_t0, iter, "EMPTY ENTER 04d orthonormalize_distributed_v");
            orthonormalize_distributed_v(0, d, NULL, Vt_R);
            BPI_DBG(rank, dbg_t0, iter, "EMPTY EXIT  04d orthonormalize_distributed_v");
            dt = cpu_timer_destroy(&timer);
            time_tracker_log_iter(rank, log_dir, "04d_power_cholesky_qr", iter, dt);

            BPI_BARRIER(rank, dbg_t0, iter, "after_04d_end_of_iter");

            const double iter_dt = cpu_timer_destroy(&iter_timer);
            mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
            time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
        }

        BPI_BARRIER(rank, dbg_t0, -1, "before_04e_rayleigh_ritz_spmm");

        cpu_timer_init(&timer, "Step 5a: Local Rayleigh-Ritz SpMM");
        BPI_DBG(rank, dbg_t0, -1, "EMPTY 04e memset U");
        memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
        dt = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "04e_power_rayleigh_ritz_spmm", dt);

        BPI_BARRIER(rank, dbg_t0, -1, "after_04e_before_04f_allreduce");

        cpu_timer_init(&timer, "Step 5b: AllReduce Rayleigh-Ritz Pass");
        BPI_DBG(rank, dbg_t0, -1, "EMPTY ENTER 04f MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        BPI_DBG(rank, dbg_t0, -1, "EMPTY EXIT  04f MPI_Allreduce");
        dt = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_allreduce", dt);

        BPI_BARRIER(rank, dbg_t0, -1, "after_04f_done");

        mem_tracker_log(rank, log_dir, "04b_power_before_free");
        mkl_free(Vt_R);
        BPI_DBG(rank, dbg_t0, -1, "DONE (empty branch)");
        return;
    }

    cpu_timer_init(&timer, "Power Init V");

    const int64_t base_idx  = (int64_t)row_ptr[0];
    const int64_t total_nnz = (int64_t)row_ptr[M_local] - base_idx;
    if (base_idx < 0 || total_nnz < 0) {
        fprintf(stderr,
                "[Rank %d] Invalid CSR bounds base_idx=%lld row_ptr[M_local]=%lld total_nnz=%lld\n",
                rank, (long long)base_idx, (long long)row_ptr[M_local], (long long)total_nnz);
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    const size_t csr_bytes = ((size_t)M_local + 1) * sizeof(MKL_INT) +
                             (size_t)total_nnz * (sizeof(MKL_INT) + sizeof(double));

    // Advise OS page cache for sequential streaming over mmap-backed CSR arrays
#ifdef POSIX_MADV_SEQUENTIAL
    advise_mmap_range(row_ptr, ((size_t)M_local + 1) * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
    if (total_nnz > 0) {
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_SEQUENTIAL);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_SEQUENTIAL);
    }
#endif

    // Switch to row-tiled zero-copy CSR streaming if CSR exceeds per-rank RAM budget or LP64 nnz limit
    const size_t  avail_ram   = get_available_ram_bytes();
    const size_t  ram_budget  = (avail_ram / (size_t)local_ranks) / 2;
    const bool    out_of_core = ((avail_ram > 0) && (csr_bytes > ram_budget)) ||
                                (total_nnz > 2147483647LL);
    const MKL_INT row_tile    = out_of_core ? ((M_local < 32768) ? M_local : 32768) : M_local;

    BPI_DBGF(rank, dbg_t0, -1,
             "CSR config: base_idx=%lld total_nnz=%lld csr_bytes=%zu local_ranks=%d "
             "avail_ram=%zu ram_budget=%zu out_of_core=%d row_tile=%lld",
             (long long)base_idx, (long long)total_nnz, csr_bytes, local_ranks,
             avail_ram, ram_budget, (int)out_of_core, (long long)row_tile);

    struct matrix_descr descr;
    memset(&descr, 0, sizeof(descr));
    descr.type = SPARSE_MATRIX_TYPE_GENERAL;

    // Reusable zero-based row_ptr scratch buffer for out-of-core tiles
    MKL_INT *tile_row_ptr = NULL;
    if (out_of_core) {
        tile_row_ptr = (MKL_INT *)aligned_alloc_64(((size_t)row_tile + 1) * sizeof(MKL_INT));
        if (!tile_row_ptr) {
            fprintf(stderr, "[Rank %d] Failed to allocate tile_row_ptr (%zu bytes)\n",
                    rank, ((size_t)row_tile + 1) * sizeof(MKL_INT));
            fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    // Single MKL handle for X^T (M_local x N) when CSR fits in page cache
    sparse_matrix_t Xt_handle = NULL;
    MKL_INT *incore_row_ptr_rebased = NULL;
    if (!out_of_core && total_nnz > 0) {
        const MKL_INT *rp_use = row_ptr;
        if (base_idx != 0) {
            incore_row_ptr_rebased = (MKL_INT *)aligned_alloc_64(((size_t)M_local + 1) * sizeof(MKL_INT));
            if (!incore_row_ptr_rebased) {
                fprintf(stderr, "[Rank %d] Failed to allocate incore_row_ptr_rebased (%zu bytes)\n",
                        rank, ((size_t)M_local + 1) * sizeof(MKL_INT));
                fflush(stderr);
                MPI_Abort(MPI_COMM_WORLD, -1);
            }
            bpi_rebase_tile_row_ptr(rank, "init_incore", row_ptr, 0, M_local,
                                    base_idx, base_idx, total_nnz,
                                    incore_row_ptr_rebased);
            rp_use = incore_row_ptr_rebased;
        }
#ifdef POSIX_MADV_WILLNEED
        BPI_DBG(rank, dbg_t0, -1, "Init ENTER POSIX_MADV_WILLNEED (in-core)");
        advise_mmap_range(col_ind + base_idx, (size_t)total_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
        advise_mmap_range(values + base_idx,  (size_t)total_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
        BPI_DBG(rank, dbg_t0, -1, "Init EXIT  POSIX_MADV_WILLNEED (in-core)");
#endif
        sparse_status_t st_create = mkl_sparse_d_create_csr(
            &Xt_handle,
            SPARSE_INDEX_BASE_ZERO,
            M_local, N,
            (MKL_INT *)rp_use,
            (MKL_INT *)(rp_use + 1),
            (MKL_INT *)(col_ind + base_idx),
            (double *)(values + base_idx)
        );
        BPI_CHECK_MKL(rank, dbg_t0, -1, st_create, "init mkl_sparse_d_create_csr(Xt_handle)");
    }

    // Check per-rank node RAM budget before allocating V (M_local x d) and Vt_R (d x d)
    const size_t v_elems       = (size_t)M_local * (size_t)d;
    const size_t v_total_bytes = (v_elems + (size_t)d * (size_t)d) * sizeof(double);
    const size_t cur_avail_ram = get_available_ram_bytes();
    const size_t per_rank_ram  = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && v_total_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] V + Vt_R (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, v_total_bytes, per_rank_ram);
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    double *V    = (double *)aligned_alloc_64(v_elems * sizeof(double));
    double *Vt_R = (double *)aligned_alloc_64((size_t)d * (size_t)d * sizeof(double));
    if (!V || !Vt_R) {
        fprintf(stderr, "[Rank %d] Failed to allocate V (%zu bytes)\n", rank, v_elems * sizeof(double));
        fflush(stderr);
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

    BPI_DBG(rank, dbg_t0, -1, "ENTER orthonormalize_distributed_v (03b)");
    orthonormalize_distributed_v(M_local, d, V, Vt_R);
    BPI_DBG(rank, dbg_t0, -1, "EXIT  orthonormalize_distributed_v (03b)");

    dt = cpu_timer_destroy(&timer);
    mem_tracker_log(rank, log_dir, "03b_power_init_V");
    time_tracker_log(rank, log_dir, "03b_power_init_V", dt);

    // Matched unconditionally with empty branch above
    BPI_BARRIER(rank, dbg_t0, -1, "after_03b_init_V");

    for (int iter = 0; iter < n_iter; ++iter) {
        cpu_timer_init(&iter_timer, "Power Iteration");
        BPI_BARRIER(rank, dbg_t0, iter, "before_04a_forward_spmm");

        // Step 1a: Forward pass U = (X^T)^T @ V (N x d)
        cpu_timer_init(&timer, "Step 1a: Local Forward SpMM");
        BPI_DBGF(rank, dbg_t0, iter, "ENTER 04a forward SpMM (out_of_core=%d)", (int)out_of_core);
        if (!out_of_core) {
            if (total_nnz == 0) {
                memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
            } else if (Xt_handle) {
                sparse_status_t st_mm = mkl_sparse_d_mm(
                    SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d
                );
                BPI_CHECK_MKL(rank, dbg_t0, iter, st_mm, "04a mkl_sparse_d_mm(in-core)");
            }
        } else {
            for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
                const MKL_INT r1        = (r0 + row_tile < M_local) ? (r0 + row_tile) : M_local;
                const MKL_INT b_rows    = r1 - r0;
                const int64_t cur_start = (int64_t)row_ptr[r0];
                const int64_t cur_nnz   = (int64_t)row_ptr[r1] - cur_start;

                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04a tile [%lld,%lld) b_rows=%lld start=%lld nnz=%lld ENTER",
                              (long long)r0, (long long)r1, (long long)b_rows,
                              (long long)cur_start, (long long)cur_nnz);

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M_local) {
                    const MKL_INT r2         = (r1 + row_tile < M_local) ? (r1 + row_tile) : M_local;
                    const int64_t next_start = (int64_t)row_ptr[r1];
                    const int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                    if (next_nnz > 0) {
                        BPI_TILE_DBGF(rank, dbg_t0, iter,
                                      "04a tile [%lld,%lld) WILLNEED next [%lld,%lld) nnz=%lld",
                                      (long long)r0, (long long)r1,
                                      (long long)r1, (long long)r2, (long long)next_nnz);
                        advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                if (cur_nnz == 0) {
                    if (r0 == 0) {
                        memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
                    }
                    BPI_TILE_DBGF(rank, dbg_t0, iter,
                                  "04a tile [%lld,%lld) EMPTY skip",
                                  (long long)r0, (long long)r1);
                    continue;
                }

                bpi_rebase_tile_row_ptr(rank, "04a", row_ptr, r0, r1,
                                        base_idx, cur_start, cur_nnz, tile_row_ptr);
#if DEBUG_POWER_ITER
                if (iter == 0) {
                    bpi_check_tile_cols(rank, "04a", N, r0, r1, col_ind + cur_start, cur_nnz);
                }
#endif

                sparse_matrix_t tile_Xt = NULL;
                sparse_status_t st_create = mkl_sparse_d_create_csr(
                    &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                    b_rows, N,
                    tile_row_ptr,
                    tile_row_ptr + 1,
                    (MKL_INT *)(col_ind + cur_start),
                    (double *)(values + cur_start)
                );
                BPI_CHECK_MKL(rank, dbg_t0, iter, st_create, "04a tile create_csr");

                const double beta = (r0 == 0) ? 0.0 : 1.0;
                if (st_create == SPARSE_STATUS_SUCCESS) {
                    sparse_status_t st_mm = mkl_sparse_d_mm(
                        SPARSE_OPERATION_TRANSPOSE, 1.0, tile_Xt, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, V + (size_t)r0 * (size_t)d, d, d,
                        beta, U, d
                    );
                    BPI_CHECK_MKL(rank, dbg_t0, iter, st_mm, "04a tile mkl_sparse_d_mm");
                    sparse_status_t st_destroy = mkl_sparse_destroy(tile_Xt);
                    BPI_CHECK_MKL(rank, dbg_t0, iter, st_destroy, "04a tile destroy");
                }

#ifdef POSIX_MADV_DONTNEED
                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04a tile [%lld,%lld) DONTNEED nnz=%lld",
                              (long long)r0, (long long)r1, (long long)cur_nnz);
                bpi_advise_dontneed_interior(col_ind + cur_start, (size_t)cur_nnz * sizeof(MKL_INT));
                bpi_advise_dontneed_interior(values + cur_start,  (size_t)cur_nnz * sizeof(double));
#endif
                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04a tile [%lld,%lld) EXIT",
                              (long long)r0, (long long)r1);
            }
        }
        dt = cpu_timer_destroy(&timer);
        BPI_DBGF(rank, dbg_t0, iter, "EXIT  04a forward SpMM dt=%.4fs", dt);
        time_tracker_log_iter(rank, log_dir, "04a_power_forward_spmm", iter, dt);

        BPI_BARRIER(rank, dbg_t0, iter, "after_04a_before_04b_allreduce");

        // Step 1b: AllReduce Forward Pass (U = sum(U_local))
        cpu_timer_init(&timer, "Step 1b: AllReduce Forward Pass");
        BPI_DBG(rank, dbg_t0, iter, "ENTER 04b MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        dt = cpu_timer_destroy(&timer);
        BPI_DBGF(rank, dbg_t0, iter, "EXIT  04b MPI_Allreduce dt=%.4fs", dt);
        time_tracker_log_iter(rank, log_dir, "04b_power_forward_allreduce", iter, dt);

        BPI_BARRIER(rank, dbg_t0, iter, "after_04b_before_04c_backward_spmm");

        // Step 2: Backward pass V = X^T @ U (M_local x d)
        cpu_timer_init(&timer, "Step 2: Local Backward SpMM");
        BPI_DBGF(rank, dbg_t0, iter, "ENTER 04c backward SpMM (out_of_core=%d)", (int)out_of_core);
        if (!out_of_core) {
            if (total_nnz == 0) {
                memset(V, 0, v_elems * sizeof(double));
            } else if (Xt_handle) {
                sparse_status_t st_mm = mkl_sparse_d_mm(
                    SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Xt_handle, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, U, d, d, 0.0, V, d
                );
                BPI_CHECK_MKL(rank, dbg_t0, iter, st_mm, "04c mkl_sparse_d_mm(in-core)");
            }
        } else {
            for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
                const MKL_INT r1        = (r0 + row_tile < M_local) ? (r0 + row_tile) : M_local;
                const MKL_INT b_rows    = r1 - r0;
                const int64_t cur_start = (int64_t)row_ptr[r0];
                const int64_t cur_nnz   = (int64_t)row_ptr[r1] - cur_start;

                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04c tile [%lld,%lld) b_rows=%lld start=%lld nnz=%lld ENTER",
                              (long long)r0, (long long)r1, (long long)b_rows,
                              (long long)cur_start, (long long)cur_nnz);

#ifdef POSIX_MADV_WILLNEED
                if (r1 < M_local) {
                    const MKL_INT r2         = (r1 + row_tile < M_local) ? (r1 + row_tile) : M_local;
                    const int64_t next_start = (int64_t)row_ptr[r1];
                    const int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                    if (next_nnz > 0) {
                        BPI_TILE_DBGF(rank, dbg_t0, iter,
                                      "04c tile [%lld,%lld) WILLNEED next [%lld,%lld) nnz=%lld",
                                      (long long)r0, (long long)r1,
                                      (long long)r1, (long long)r2, (long long)next_nnz);
                        advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                        advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                    }
                }
#endif
                if (cur_nnz == 0) {
                    memset(V + (size_t)r0 * (size_t)d, 0, (size_t)b_rows * (size_t)d * sizeof(double));
                    BPI_TILE_DBGF(rank, dbg_t0, iter,
                                  "04c tile [%lld,%lld) EMPTY zeroed",
                                  (long long)r0, (long long)r1);
                    continue;
                }

                bpi_rebase_tile_row_ptr(rank, "04c", row_ptr, r0, r1,
                                        base_idx, cur_start, cur_nnz, tile_row_ptr);

                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04c tile [%lld,%lld) ENTER create_csr",
                              (long long)r0, (long long)r1);
                sparse_matrix_t tile_Xt = NULL;
                sparse_status_t st_create = mkl_sparse_d_create_csr(
                    &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                    b_rows, N,
                    tile_row_ptr,
                    tile_row_ptr + 1,
                    (MKL_INT *)(col_ind + cur_start),
                    (double *)(values + cur_start)
                );
                BPI_CHECK_MKL(rank, dbg_t0, iter, st_create, "04c tile create_csr");

                if (st_create == SPARSE_STATUS_SUCCESS) {
                    BPI_TILE_DBGF(rank, dbg_t0, iter,
                                  "04c tile [%lld,%lld) ENTER mkl_sparse_d_mm",
                                  (long long)r0, (long long)r1);
                    sparse_status_t st_mm = mkl_sparse_d_mm(
                        SPARSE_OPERATION_NON_TRANSPOSE, 1.0, tile_Xt, descr,
                        SPARSE_LAYOUT_ROW_MAJOR, U, d, d,
                        0.0, V + (size_t)r0 * (size_t)d, d
                    );
                    BPI_CHECK_MKL(rank, dbg_t0, iter, st_mm, "04c tile mkl_sparse_d_mm");

                    BPI_TILE_DBGF(rank, dbg_t0, iter,
                                  "04c tile [%lld,%lld) ENTER destroy",
                                  (long long)r0, (long long)r1);
                    sparse_status_t st_destroy = mkl_sparse_destroy(tile_Xt);
                    BPI_CHECK_MKL(rank, dbg_t0, iter, st_destroy, "04c tile destroy");
                }

#ifdef POSIX_MADV_DONTNEED
                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04c tile [%lld,%lld) DONTNEED nnz=%lld",
                              (long long)r0, (long long)r1, (long long)cur_nnz);
                bpi_advise_dontneed_interior(col_ind + cur_start, (size_t)cur_nnz * sizeof(MKL_INT));
                bpi_advise_dontneed_interior(values + cur_start,  (size_t)cur_nnz * sizeof(double));
#endif
                BPI_TILE_DBGF(rank, dbg_t0, iter,
                              "04c tile [%lld,%lld) EXIT",
                              (long long)r0, (long long)r1);
            }
        }
        dt = cpu_timer_destroy(&timer);
        BPI_DBGF(rank, dbg_t0, iter, "EXIT  04c backward SpMM dt=%.4fs", dt);
        time_tracker_log_iter(rank, log_dir, "04c_power_backward_spmm", iter, dt);

        BPI_BARRIER(rank, dbg_t0, iter, "after_04c_before_04d_cholesky_qr");

        // Step 3 & 4: Orthonormalize V in-place via distributed Cholesky QR
        cpu_timer_init(&timer, "Step 3 & 4: Distributed Cholesky QR");
        BPI_DBG(rank, dbg_t0, iter, "ENTER 04d orthonormalize_distributed_v");
        orthonormalize_distributed_v(M_local, d, V, Vt_R);
        dt = cpu_timer_destroy(&timer);
        BPI_DBGF(rank, dbg_t0, iter, "EXIT  04d orthonormalize_distributed_v dt=%.4fs", dt);
        time_tracker_log_iter(rank, log_dir, "04d_power_cholesky_qr", iter, dt);

        BPI_BARRIER(rank, dbg_t0, iter, "after_04d_end_of_iter");

        const double iter_dt = cpu_timer_destroy(&iter_timer);
        mem_tracker_log_iter(rank, log_dir, "04_power_iter", iter);
        time_tracker_log_iter(rank, log_dir, "04_power_iter_total", iter, iter_dt);
    }

    BPI_BARRIER(rank, dbg_t0, -1, "before_04e_rayleigh_ritz_spmm");

    // Step 5a: Final Rayleigh-Ritz projection U = (X^T)^T @ V
    cpu_timer_init(&timer, "Step 5a: Local Rayleigh-Ritz SpMM");
    BPI_DBGF(rank, dbg_t0, -1, "ENTER 04e rayleigh_ritz SpMM (out_of_core=%d)", (int)out_of_core);
    if (!out_of_core) {
        if (total_nnz == 0) {
            memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
        } else if (Xt_handle) {
            sparse_status_t st_mm = mkl_sparse_d_mm(
                SPARSE_OPERATION_TRANSPOSE, 1.0, Xt_handle, descr,
                SPARSE_LAYOUT_ROW_MAJOR, V, d, d, 0.0, U, d
            );
            BPI_CHECK_MKL(rank, dbg_t0, -1, st_mm, "04e mkl_sparse_d_mm(in-core)");
        }
    } else {
        for (MKL_INT r0 = 0; r0 < M_local; r0 += row_tile) {
            const MKL_INT r1        = (r0 + row_tile < M_local) ? (r0 + row_tile) : M_local;
            const MKL_INT b_rows    = r1 - r0;
            const int64_t cur_start = (int64_t)row_ptr[r0];
            const int64_t cur_nnz   = (int64_t)row_ptr[r1] - cur_start;

            BPI_TILE_DBGF(rank, dbg_t0, -1,
                          "04e tile [%lld,%lld) b_rows=%lld start=%lld nnz=%lld ENTER",
                          (long long)r0, (long long)r1, (long long)b_rows,
                          (long long)cur_start, (long long)cur_nnz);

#ifdef POSIX_MADV_WILLNEED
            if (r1 < M_local) {
                const MKL_INT r2         = (r1 + row_tile < M_local) ? (r1 + row_tile) : M_local;
                const int64_t next_start = (int64_t)row_ptr[r1];
                const int64_t next_nnz   = (int64_t)row_ptr[r2] - next_start;
                if (next_nnz > 0) {
                    advise_mmap_range(col_ind + next_start, (size_t)next_nnz * sizeof(MKL_INT), POSIX_MADV_WILLNEED);
                    advise_mmap_range(values + next_start,  (size_t)next_nnz * sizeof(double),  POSIX_MADV_WILLNEED);
                }
            }
#endif
            if (cur_nnz == 0) {
                if (r0 == 0) {
                    memset(U, 0, (size_t)N * (size_t)d * sizeof(double));
                }
                BPI_TILE_DBGF(rank, dbg_t0, -1,
                              "04e tile [%lld,%lld) EMPTY skip",
                              (long long)r0, (long long)r1);
                continue;
            }

            bpi_rebase_tile_row_ptr(rank, "04e", row_ptr, r0, r1,
                                    base_idx, cur_start, cur_nnz, tile_row_ptr);

            sparse_matrix_t tile_Xt = NULL;
            sparse_status_t st_create = mkl_sparse_d_create_csr(
                &tile_Xt, SPARSE_INDEX_BASE_ZERO,
                b_rows, N,
                tile_row_ptr,
                tile_row_ptr + 1,
                (MKL_INT *)(col_ind + cur_start),
                (double *)(values + cur_start)
            );
            BPI_CHECK_MKL(rank, dbg_t0, -1, st_create, "04e tile create_csr");

            const double beta = (r0 == 0) ? 0.0 : 1.0;
            if (st_create == SPARSE_STATUS_SUCCESS) {
                sparse_status_t st_mm = mkl_sparse_d_mm(
                    SPARSE_OPERATION_TRANSPOSE, 1.0, tile_Xt, descr,
                    SPARSE_LAYOUT_ROW_MAJOR, V + (size_t)r0 * (size_t)d, d, d,
                    beta, U, d
                );
                BPI_CHECK_MKL(rank, dbg_t0, -1, st_mm, "04e tile mkl_sparse_d_mm");
                sparse_status_t st_destroy = mkl_sparse_destroy(tile_Xt);
                BPI_CHECK_MKL(rank, dbg_t0, -1, st_destroy, "04e tile destroy");
            }

#ifdef POSIX_MADV_DONTNEED
            bpi_advise_dontneed_interior(col_ind + cur_start, (size_t)cur_nnz * sizeof(MKL_INT));
            bpi_advise_dontneed_interior(values + cur_start,  (size_t)cur_nnz * sizeof(double));
#endif
            BPI_TILE_DBGF(rank, dbg_t0, -1,
                          "04e tile [%lld,%lld) EXIT",
                          (long long)r0, (long long)r1);
        }
    }
    dt = cpu_timer_destroy(&timer);
    BPI_DBGF(rank, dbg_t0, -1, "EXIT  04e rayleigh_ritz SpMM dt=%.4fs", dt);
    time_tracker_log(rank, log_dir, "04e_power_rayleigh_ritz_spmm", dt);

    BPI_BARRIER(rank, dbg_t0, -1, "after_04e_before_04f_allreduce");

    // Step 5b: AllReduce Rayleigh-Ritz Pass
    cpu_timer_init(&timer, "Step 5b: AllReduce Rayleigh-Ritz Pass");
    BPI_DBG(rank, dbg_t0, -1, "ENTER 04f MPI_Allreduce");
    MPI_Allreduce(MPI_IN_PLACE, U, N * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    dt = cpu_timer_destroy(&timer);
    BPI_DBGF(rank, dbg_t0, -1, "EXIT  04f MPI_Allreduce dt=%.4fs", dt);
    time_tracker_log(rank, log_dir, "04f_power_rayleigh_ritz_allreduce", dt);

    BPI_BARRIER(rank, dbg_t0, -1, "after_04f_done");

    if (Xt_handle) {
        mkl_sparse_destroy(Xt_handle);
    }
    if (incore_row_ptr_rebased) {
        mkl_free(incore_row_ptr_rebased);
    }
    if (tile_row_ptr) {
        mkl_free(tile_row_ptr);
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
    BPI_DBG(rank, dbg_t0, -1, "DONE");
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
