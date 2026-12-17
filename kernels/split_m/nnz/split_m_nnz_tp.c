#define _XOPEN_SOURCE 700

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "../../kernels.h"
#include "../utils.h"

#define NNZ_SAMPLE_TARGET 4096

static const unsigned char *map_bed_span(
    const int fd,
    const off_t byte_offset,
    const size_t span_bytes,
    void **out_mapped,
    size_t *out_map_len
) {
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    const off_t  page_mask      = ~(off_t)(page_size - 1);
    const off_t  aligned_offset = byte_offset & page_mask;
    const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
    const size_t map_len        = span_bytes + page_delta;

    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
    if (mapped == MAP_FAILED) {
        *out_mapped  = MAP_FAILED;
        *out_map_len = 0;
        return NULL;
    }

#ifdef POSIX_MADV_SEQUENTIAL
    posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    *out_mapped  = mapped;
    *out_map_len = map_len;
    return (const unsigned char *)mapped + page_delta;
}

/**
 * Estimates the cumulative NNZ profile across [0, M_global) via distributed
 * strided pread sampling and computes NNZ-balanced column boundaries [j_start, j_end).
 */
static int compute_nnz_balanced_splits(
    const int fd, const MKL_INT N, const MKL_INT M_global,
    const size_t bytes_per_snp, const int rank, const int world_size,
    const char *log_dir, MKL_INT *out_j_start, MKL_INT *out_j_end
) {
    if (M_global <= 0 || world_size <= 0) {
        *out_j_start = 0;
        *out_j_end   = 0;
        return 0;
    }

    CPUTimer step_timer;
    double   step_dt = 0.0;

    cpu_timer_init(&step_timer, "NNZ Sampling Pread");
    const MKL_INT stride      = (M_global > NNZ_SAMPLE_TARGET) ? (M_global / NNZ_SAMPLE_TARGET) : 1;
    const MKL_INT num_samples = (M_global - 1) / stride + 1;

    MKL_INT s_start = 0, s_end = 0;
    get_start_end(num_samples, rank, world_size, &s_start, &s_end);
    const MKL_INT local_samples = (s_end > s_start) ? (s_end - s_start) : 0;

    uint64_t *local_weights = (local_samples > 0)
        ? (uint64_t *)malloc((size_t)local_samples * sizeof(uint64_t))
        : NULL;
    unsigned char *snp_buf = (local_samples > 0)
        ? (unsigned char *)aligned_alloc_64(bytes_per_snp)
        : NULL;

    if (local_samples > 0 && (!local_weights || !snp_buf)) {
        free(local_weights);
        if (snp_buf) mkl_free(snp_buf);
        return -4;
    }

    const MKL_INT full_bytes = N / 4;
    const MKL_INT tail_base  = full_bytes * 4;
    const int     has_tail   = (tail_base < N);
    const uint8_t tail_mask  = has_tail
        ? (uint8_t)(((1u << ((N - tail_base) * 2)) - 1u) & 0xAAu)
        : 0;

    for (MKL_INT idx = 0; idx < local_samples; ++idx) {
        const MKL_INT j      = (s_start + idx) * stride;
        const off_t   offset = 3 + (off_t)j * (off_t)bytes_per_snp;

        size_t bytes_read = 0;
        while (bytes_read < bytes_per_snp) {
            ssize_t ret = pread(
                fd, snp_buf + bytes_read,
                bytes_per_snp - bytes_read,
                offset + (off_t)bytes_read
            );
            if (ret < 0 && errno == EINTR) continue;
            if (ret <= 0) {
                free(local_weights);
                mkl_free(snp_buf);
                return -5;
            }
            bytes_read += (size_t)ret;
        }

        // +1 pseudo-count prevents degenerate empty stretches on monomorphic regions
        local_weights[idx] = (uint64_t)count_bed_row_nnz(snp_buf, full_bytes, has_tail, tail_mask) + 1ULL;
    }

    if (snp_buf) mkl_free(snp_buf);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02b_load_plink_nnz_pread", step_dt);

    cpu_timer_init(&step_timer, "NNZ Sampling Allgather");
    uint64_t *all_weights = (uint64_t *)malloc((size_t)num_samples * sizeof(uint64_t));
    int      *recvcounts  = (int *)malloc((size_t)world_size * sizeof(int));
    int      *displs      = (int *)malloc((size_t)world_size * sizeof(int));

    if (!all_weights || !recvcounts || !displs) {
        free(local_weights);
        free(all_weights);
        free(recvcounts);
        free(displs);
        return -4;
    }

    for (int r = 0; r < world_size; ++r) {
        MKL_INT rs = 0, re = 0;
        get_start_end(num_samples, r, world_size, &rs, &re);
        recvcounts[r] = (int)(re - rs);
        displs[r]     = (int)rs;
    }

    MPI_Allgatherv(
        local_weights, (int)local_samples, MPI_UINT64_T,
        all_weights, recvcounts, displs, MPI_UINT64_T,
        MPI_COMM_WORLD
    );

    free(local_weights);
    free(recvcounts);
    free(displs);

    // Build piecewise-linear cumulative weight array over sampled segments
    double *cum_w = (double *)malloc(((size_t)num_samples + 1) * sizeof(double));
    if (!cum_w) {
        free(all_weights);
        return -4;
    }

    cum_w[0] = 0.0;
    for (MKL_INT s = 0; s < num_samples; ++s) {
        const MKL_INT j0      = s * stride;
        const MKL_INT j1      = (M_global - j0 < stride) ? M_global : (j0 + stride);
        const MKL_INT seg_len = j1 - j0;
        cum_w[s + 1] = cum_w[s] + (double)all_weights[s] * (double)seg_len;
    }
    free(all_weights);

    const double total_w = cum_w[num_samples];

    // Compute exact cuts [0 .. world_size] deterministically on every rank
    MKL_INT prev_cut = 0;
    MKL_INT my_start = 0;
    MKL_INT my_end   = M_global;

    for (int r = 1; r <= world_size; ++r) {
        MKL_INT cut = M_global;
        if (r < world_size && total_w > 0.0) {
            const double target = total_w * ((double)r / (double)world_size);

            // Binary search for segment containing target cumulative weight
            MKL_INT lo = 0, hi = num_samples - 1;
            while (lo < hi) {
                MKL_INT mid = lo + (hi - lo) / 2;
                if (cum_w[mid + 1] < target) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            const MKL_INT j0      = lo * stride;
            const MKL_INT j1      = (M_global - j0 < stride) ? M_global : (j0 + stride);
            const MKL_INT seg_len = j1 - j0;
            const double  seg_w   = cum_w[lo + 1] - cum_w[lo];
            const double  frac    = (seg_w > 0.0) ? ((target - cum_w[lo]) / seg_w) : 0.0;

            cut = j0 + (MKL_INT)(frac * (double)seg_len + 0.5);
            if (cut < prev_cut) cut = prev_cut;
            if (cut > M_global) cut = M_global;
        }

        if (r - 1 == rank) {
            my_start = prev_cut;
            my_end   = cut;
        }
        prev_cut = cut;
    }

    free(cum_w);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02c_load_plink_nnz_allgather", step_dt);

    *out_j_start = my_start;
    *out_j_end   = my_end;
    return 0;
}

/**
 * Loads an NNZ-balanced contiguous SNP slice [j_start, j_end) of PLINK .bed
 * directly into local transposed CSR arrays X^T (M_local x N) with sample
 * col_ind in [0 .. N - 1], caching the slice in heap RAM when within per-rank
 * budget and falling back to page-aligned mmap otherwise.
 */
int load_plink_split_m_nnz_tp(
    const char *prefix, const char *log_dir,
    const int rank, const int world_size,
    double *load_time, MKL_INT *out_N,
    MKL_INT *out_M_local, MKL_INT *out_M_glob,
    MKL_INT *out_nnz, MKL_INT **out_row_ptr,
    MKL_INT **out_col_ind, double **out_values
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time (nnz-balanced)");

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    // --- STEP 1: Parse global N and M on Rank 0 ---
    cpu_timer_init(&step_timer, "Load Meta Bcast");
    if (rank == 0) {
        snprintf(path_buf, sizeof(path_buf), "%s/data.fam", prefix);
        N = count_file_lines(path_buf);

        snprintf(path_buf, sizeof(path_buf), "%s/data.bim", prefix);
        M_global = count_file_lines(path_buf);
    }

    MPI_Bcast(&N, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M_global, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02a_load_plink_meta_bcast", step_dt);

    if (N <= 0 || M_global <= 0) return -1;

    // --- STEP 2: Open .bed, Validate Header & Global File Size ---
    snprintf(path_buf, sizeof(path_buf), "%s/data.bed", prefix);
    int fd = open(path_buf, O_RDONLY);
    if (fd < 0) return -2;

    unsigned char header[3];
    if (pread(fd, header, 3, 0) != 3 ||
        header[0] != 0x6C || header[1] != 0x1B || header[2] != 0x01) {
        close(fd);
        return -3;
    }

    const size_t bytes_per_snp = ((size_t)N + 3) / 4;
    const off_t  header_bytes  = 3;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < header_bytes ||
        (size_t)(st.st_size - header_bytes) / bytes_per_snp < (size_t)M_global) {
        close(fd);
        return -5;
    }

    // --- STEP 3: Compute NNZ-Balanced SNP Range [j_start, j_end) ---
    MKL_INT j_start = 0, j_end = 0;
    int split_err = compute_nnz_balanced_splits(
        fd, N, M_global, bytes_per_snp,
        rank, world_size, log_dir, &j_start, &j_end
    );
    if (split_err != 0) {
        close(fd);
        return split_err;
    }

    const MKL_INT M_local = (j_end > j_start) ? (j_end - j_start) : 0;

    // --- Synchronize RAM measurement across ranks before any large alloc ---
    MPI_Barrier(MPI_COMM_WORLD);

    if (M_local == 0) {
        close(fd);
        MKL_INT *row_ptr = (MKL_INT *)calloc(1, sizeof(MKL_INT));
        if (!row_ptr) return -4;

        *load_time   = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

        *out_N       = N;
        *out_M_glob  = M_global;
        *out_M_local = 0;
        *out_nnz     = 0;
        *out_row_ptr = row_ptr;
        *out_col_ind = NULL;
        *out_values  = NULL;
        return 0;
    }

    // --- STEP 4: RAM Cache vs Page-Aligned Contiguous mmap of [j_start, j_end) ---
    const off_t  byte_offset = 3 + (off_t)j_start * (off_t)bytes_per_snp;
    const size_t local_bytes = (size_t)M_local * bytes_per_snp;

    const int    local_ranks   = get_local_node_ranks();
    const size_t avail_ram     = get_available_ram_bytes();
    const size_t per_rank_ram  = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;
    const size_t row_ptr_bytes = ((size_t)M_local + 1) * sizeof(MKL_INT);

    if (per_rank_ram > 0 && row_ptr_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] row_ptr (%zu bytes) exceeds per-rank RAM (%zu bytes)\n",
                rank, row_ptr_bytes, per_rank_ram);
        close(fd);
        return -4;
    }

    const size_t safe_ram_budget = (per_rank_ram > row_ptr_bytes)
        ? (size_t)((double)(per_rank_ram - row_ptr_bytes) * 0.75)
        : 0;

    unsigned char       *heap_buf = NULL;
    void                *mapped   = MAP_FAILED;
    size_t               map_len  = 0;
    const unsigned char *raw_buf  = NULL;
    int                  use_ram  = (safe_ram_budget > 0 && local_bytes <= safe_ram_budget);

    if (use_ram) {
        heap_buf = (unsigned char *)malloc(local_bytes);
        if (heap_buf) {
            size_t total_read = 0;
            while (total_read < local_bytes) {
                ssize_t r = pread(fd, heap_buf + total_read,
                                  local_bytes - total_read,
                                  byte_offset + (off_t)total_read);
                if (r < 0 && errno == EINTR) continue;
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
        raw_buf = map_bed_span(fd, byte_offset, local_bytes, &mapped, &map_len);
        if (!raw_buf) {
            close(fd);
            return -4;
        }
    }
    close(fd);

    // --- STEP 5: Build Local X^T CSR Matrix (M_local x N) Directly ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    MKL_INT *row_ptr = (MKL_INT *)malloc(row_ptr_bytes);
    if (!row_ptr) {
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        return -4;
    }
    row_ptr[0] = 0;

    const MKL_INT full_bytes = N / 4;
    const MKL_INT tail_base  = full_bytes * 4;
    const int     has_tail   = (tail_base < N);
    const uint8_t tail_mask  = has_tail
        ? (uint8_t)(((1u << ((N - tail_base) * 2)) - 1u) & 0xAAu)
        : 0;

    // Pass 1: Count non-zeros per SNP row directly into row_ptr[j + 1]
    #pragma omp parallel for schedule(static) if(use_ram)
    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_ptr = raw_buf + (size_t)j * bytes_per_snp;
        row_ptr[j + 1] = count_bed_row_nnz(snp_ptr, full_bytes, has_tail, tail_mask);
    }

    // Prefix sum to obtain exact CSR row offsets and total_nnz
    for (MKL_INT j = 0; j < M_local; ++j) {
        row_ptr[j + 1] += row_ptr[j];
    }
    const MKL_INT total_nnz = row_ptr[M_local];
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02d_load_plink_pass1_nnz", step_dt);

    // Check per-rank node RAM budget before allocating col_ind + values (row_ptr already allocated)
    cpu_timer_init(&step_timer, "Load Pass 2 CSR");
    const size_t nnz_alloc_elems = (total_nnz > 0) ? (size_t)total_nnz : 1;
    const size_t csr_alloc_bytes = nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double));

    size_t cur_avail_ram    = get_available_ram_bytes();
    size_t cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;

    // If holding heap_buf leaves too little RAM for col_ind/values, drop cache & fallback to mmap
    if (heap_buf && cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        free(heap_buf);
        heap_buf = NULL;
        use_ram  = 0;

        int fd2 = open(path_buf, O_RDONLY);
        if (fd2 < 0) {
            free(row_ptr);
            return -2;
        }

        raw_buf = map_bed_span(fd2, byte_offset, local_bytes, &mapped, &map_len);
        close(fd2);
        if (!raw_buf) {
            free(row_ptr);
            return -4;
        }

        cur_avail_ram    = get_available_ram_bytes();
        cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    }

    if (cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] Local CSR allocation (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, csr_alloc_bytes, cur_per_rank_ram);
        free(row_ptr);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        return -4;
    }

    MKL_INT *col_ind = (MKL_INT *)malloc(nnz_alloc_elems * sizeof(MKL_INT));
    double  *values  = (double *)malloc(nnz_alloc_elems * sizeof(double));

    if (!col_ind || !values) {
        free(row_ptr);
        free(col_ind);
        free(values);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        return -4;
    }

    if (!use_ram && mapped != MAP_FAILED) {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    }

    // Pass 2: Stream sequentially into col_ind [0 .. N - 1] and values (no scatter/curr_pos)
    #pragma omp parallel for schedule(static) if(use_ram)
    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_ptr = raw_buf + (size_t)j * bytes_per_snp;
        decode_bed_row(snp_ptr, full_bytes, has_tail, tail_base, N, col_ind, values, row_ptr[j]);
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02e_load_plink_pass2_csr", step_dt);

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, map_len);

    *load_time   = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

    *out_N       = N;
    *out_M_glob  = M_global;
    *out_M_local = M_local;
    *out_nnz     = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values  = values;

    return 0;
}

int run_split_m_nnz_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
) {
    CPUTimer stage_timer;
    double   stage_dt = 0.0;

    mem_tracker_log(rank, log_dir, "01_start");
    time_tracker_init(rank, log_dir);

    MKL_INT  N = 0, M_global = 0, M_local = 0, local_nnz = 0;
    MKL_INT *row_ptr = NULL;
    MKL_INT *col_ind = NULL;
    double  *values  = NULL;

    int err_data = load_plink_split_m_nnz_tp(
        read_prefix, log_dir, rank, world_size,
        load_data_time, &N, &M_local,
        &M_global, &local_nnz, &row_ptr,
        &col_ind, &values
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

    // Report NNZ balance across ranks
    cpu_timer_init(&stage_timer, "NNZ Balance Reduce");
    MKL_INT min_nnz = 0, max_nnz = 0, global_nnz = 0;
    MPI_Reduce(&local_nnz, &min_nnz,    1, MPI_MKL_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_nnz, &max_nnz,    1, MPI_MKL_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "03_nnz_balance_reduce", stage_dt);

    if (rank == 0) {
        double mean_nnz  = (double)global_nnz / (double)world_size;
        double imbalance = (mean_nnz > 0.0) ? ((double)max_nnz / mean_nnz) : 1.0;
        printf("NNZ-balanced partition: min_nnz=%lld, max_nnz=%lld, max/mean=%.3f\n",
               (long long)min_nnz, (long long)max_nnz, imbalance);
    }

    cpu_timer_init(&stage_timer, "Alloc K_nb");
    MKL_INT N_start = 0, N_end = 0;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    const MKL_INT N_local    = (N_end > N_start) ? (N_end - N_start) : 0;
    const size_t  k_nb_bytes = (size_t)N_local * (size_t)num_K_nbs * sizeof(MKL_INT);

    if (k_nb_bytes > 0) {
        const int    local_ranks  = get_local_node_ranks();
        const size_t avail_ram    = get_available_ram_bytes();
        const size_t per_rank_ram = avail_ram / (size_t)local_ranks;
        if (avail_ram > 0 && k_nb_bytes > per_rank_ram) {
            fprintf(stderr, "[Rank %d] K_nb (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                    rank, k_nb_bytes, per_rank_ram);
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    MKL_INT *K_nb = (k_nb_bytes > 0)
        ? (MKL_INT *)aligned_alloc_64(k_nb_bytes)
        : NULL;
    if (k_nb_bytes > 0 && !K_nb) {
        fprintf(stderr, "[Rank %d] Failed to allocate K_nb (%zu bytes)\n", rank, k_nb_bytes);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "03a_alloc_K_nb");
    time_tracker_log(rank, log_dir, "03a_alloc_K_nb", stage_dt);

    cpu_timer_init(&stage_timer, "Calculate split_m_nnz");
    calculate_split_m_tp(
        N, M_local, M_global, rank, world_size, d,
        n_iter, num_K_nbs, row_ptr, col_ind, values,
        log_dir, K_nb, block_power_time, knn_time, seed
    );
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_m_nnz");
    time_tracker_log(rank, log_dir, "07_calculate_split_m_nnz_total", stage_dt);

    int save_err = save_dist_mat_bin_split_m(
        save_path, log_dir, N, seed, d,
        n_iter, num_K_nbs, K_nb, rank,
        world_size, save_time
    );

    if (K_nb)    mkl_free(K_nb);
    if (row_ptr) free(row_ptr);
    if (col_ind) free(col_ind);
    if (values)  free(values);

    *N_glob_out = N;
    *M_glob_out = M_global;
    *nnz_out    = global_nnz;

    mem_tracker_finish(rank, log_dir, world_size);
    time_tracker_finish(rank, log_dir, world_size);
    return save_err;
}
