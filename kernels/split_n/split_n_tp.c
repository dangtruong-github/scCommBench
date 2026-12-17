#define _XOPEN_SOURCE 700

#include <errno.h>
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
 * Counts non-zero genotypes (0b10 -> 1.0, 0b11 -> 2.0) in a 4-sample-aligned
 * PLINK .bed slice using alignment-safe 64-bit popcounts (with LUT fallback).
 */
static const unsigned char *map_full_bed(
    const int fd,
    const size_t total_bed_size,
    const size_t bytes_per_snp,
    const long page_size,
    void **out_mapped
) {
    void *mapped = mmap(NULL, total_bed_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        *out_mapped = MAP_FAILED;
        return NULL;
    }

    // Use RANDOM advice when each SNP spans multiple OS pages to avoid faulting other ranks' pages
    if (bytes_per_snp > (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_RANDOM
        posix_madvise(mapped, total_bed_size, POSIX_MADV_RANDOM);
#endif
    } else {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, total_bed_size, POSIX_MADV_SEQUENTIAL);
#endif
    }

    *out_mapped = mapped;
    return (const unsigned char *)mapped + 3;
}

/**
 * Populates heap_buf (M_global * slice_bytes) with each SNP's 4-sample-aligned
 * byte slice [b_start, b_end) via pread. Returns 1 on success, 0 on fallback.
 */
static int pread_row_slices_to_heap(
    const int fd,
    unsigned char *heap_buf,
    const MKL_INT M_global,
    const size_t bytes_per_snp,
    const size_t b_start,
    const size_t slice_bytes
) {
    const size_t local_bytes = (size_t)M_global * slice_bytes;

    // Contiguous read when each rank's slice spans the full SNP record
    if (slice_bytes == bytes_per_snp) {
        size_t total_read = 0;
        while (total_read < local_bytes) {
            ssize_t r = pread(
                fd, heap_buf + total_read,
                local_bytes - total_read,
                (off_t)3 + (off_t)total_read
            );
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return 0;
            total_read += (size_t)r;
        }
        return 1;
    }

    // Batch small-N SNPs through a 4 MB staging buffer to amortize pread syscalls
    if (bytes_per_snp < 65536ULL) {
        const size_t target_stage = 4ULL * 1024ULL * 1024ULL;
        MKL_INT snps_per_chunk = (MKL_INT)(target_stage / bytes_per_snp);
        if (snps_per_chunk < 1) snps_per_chunk = 1;
        if (snps_per_chunk > M_global) snps_per_chunk = M_global;

        unsigned char *stage_buf = (unsigned char *)malloc((size_t)snps_per_chunk * bytes_per_snp);
        if (stage_buf) {
            for (MKL_INT j0 = 0; j0 < M_global; j0 += snps_per_chunk) {
                const MKL_INT cnt         = (M_global - j0 < snps_per_chunk) ? (M_global - j0) : snps_per_chunk;
                const size_t  chunk_bytes = (size_t)cnt * bytes_per_snp;
                const off_t   chunk_off   = (off_t)3 + (off_t)j0 * (off_t)bytes_per_snp;

                size_t chunk_read = 0;
                while (chunk_read < chunk_bytes) {
                    ssize_t r = pread(
                        fd, stage_buf + chunk_read,
                        chunk_bytes - chunk_read,
                        chunk_off + (off_t)chunk_read
                    );
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) {
                        free(stage_buf);
                        return 0;
                    }
                    chunk_read += (size_t)r;
                }

                for (MKL_INT k = 0; k < cnt; ++k) {
                    memcpy(
                        heap_buf + (size_t)(j0 + k) * slice_bytes,
                        stage_buf + (size_t)k * bytes_per_snp + b_start,
                        slice_bytes
                    );
                }
            }
            free(stage_buf);
            return 1;
        }
    }

    // Direct per-SNP pread when each SNP is large or staging allocation failed
    for (MKL_INT j = 0; j < M_global; ++j) {
        const off_t    snp_off  = (off_t)3 + (off_t)j * (off_t)bytes_per_snp + (off_t)b_start;
        unsigned char *dst_ptr  = heap_buf + (size_t)j * slice_bytes;
        size_t         snp_read = 0;

        while (snp_read < slice_bytes) {
            ssize_t r = pread(
                fd, dst_ptr + snp_read,
                slice_bytes - snp_read,
                snp_off + (off_t)snp_read
            );
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return 0;
            snp_read += (size_t)r;
        }
    }
    return 1;
}

/**
 * Loads a 4-sample-aligned row partition [N_start, N_end) of PLINK .bed
 * directly into local transposed CSR arrays X_local^T (M_global x N_local)
 * with local sample indices col_ind in [0 .. N_local - 1].
 */
int load_plink_split_n_tp(
    const char *prefix, const char *log_dir,
    const int rank, const int world_size,
    double *load_time, MKL_INT *out_N_glob,
    MKL_INT *out_N_start, MKL_INT *out_N_end,
    MKL_INT *out_M_glob, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time (split_n)");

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

    // --- STEP 2: Compute 4-Sample-Aligned Row Range per Rank ---
    MKL_INT N_start = 0, N_end = 0;
    get_start_end_4aligned(N, rank, world_size, &N_start, &N_end);
    const MKL_INT N_local = N_end - N_start;

    // --- Synchronize RAM measurement across ranks before any large alloc ---
    MPI_Barrier(MPI_COMM_WORLD);

    if (N_local == 0) {
        MKL_INT *row_ptr = (MKL_INT *)calloc(1, sizeof(MKL_INT));
        if (!row_ptr) return -4;

        *load_time   = cpu_timer_destroy(&timer);
        time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

        *out_N_glob  = N;
        *out_N_start = N_start;
        *out_N_end   = N_end;
        *out_M_glob  = M_global;
        *out_nnz     = 0;
        *out_row_ptr = row_ptr;
        *out_col_ind = NULL;
        *out_values  = NULL;
        return 0;
    }

    const size_t bytes_per_snp = ((size_t)N + 3) / 4;

    // --- STEP 3: Open .bed, Validate Header & Size, and Select RAM vs mmap ---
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
    if (fstat(fd, &st) != 0 || st.st_size < 3 ||
        (size_t)(st.st_size - 3) / bytes_per_snp < (size_t)M_global) {
        close(fd);
        return -5;
    }

    const size_t total_bed_size = 3 + (size_t)M_global * bytes_per_snp;

    const int    local_ranks   = get_local_node_ranks();
    const size_t avail_ram     = get_available_ram_bytes();
    const size_t per_rank_ram  = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;
    const size_t row_ptr_bytes = ((size_t)M_global + 1) * sizeof(MKL_INT);

    if (per_rank_ram > 0 && row_ptr_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] row_ptr (%zu bytes) exceeds per-rank RAM (%zu bytes)\n",
                rank, row_ptr_bytes, per_rank_ram);
        close(fd);
        return -4;
    }

    const size_t safe_ram_budget = (per_rank_ram > row_ptr_bytes)
        ? (size_t)((double)(per_rank_ram - row_ptr_bytes) * 0.75)
        : 0;

    const MKL_INT b_start     = N_start / 4;
    const MKL_INT b_end       = (N_end + 3) / 4;
    const size_t  slice_bytes = (size_t)(b_end - b_start);
    const size_t  local_bytes = (size_t)M_global * slice_bytes;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    unsigned char       *heap_buf   = NULL;
    void                *mapped     = MAP_FAILED;
    const unsigned char *raw_buf    = NULL;
    const unsigned char *base_buf   = NULL;
    size_t               snp_stride = bytes_per_snp;
    int                  use_ram    = (safe_ram_budget > 0 && local_bytes <= safe_ram_budget);

    if (use_ram) {
        heap_buf = (unsigned char *)malloc(local_bytes);
        if (heap_buf) {
            if (pread_row_slices_to_heap(fd, heap_buf, M_global, bytes_per_snp, (size_t)b_start, slice_bytes)) {
                base_buf   = heap_buf;
                snp_stride = slice_bytes;
            } else {
                free(heap_buf);
                heap_buf = NULL;
                use_ram  = 0;
            }
        } else {
            use_ram = 0;
        }
    }

    if (!use_ram) {
        raw_buf = map_full_bed(fd, total_bed_size, bytes_per_snp, page_size, &mapped);
        if (!raw_buf) {
            close(fd);
            return -4;
        }
        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;
    }
    close(fd);

    // --- STEP 4: Build Local X_local^T CSR Matrix (M_global x N_local) Directly ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    MKL_INT *row_ptr = (MKL_INT *)malloc(row_ptr_bytes);
    if (!row_ptr) {
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
        return -4;
    }
    row_ptr[0] = 0;

    const int     has_tail        = (N_end == N) && ((N % 4) != 0);
    const MKL_INT full_bytes      = has_tail ? (b_end - b_start - 1) : (b_end - b_start);
    const MKL_INT tail_local_base = full_bytes * 4;
    const uint8_t tail_mask       = has_tail
        ? (uint8_t)(((1u << ((N_local - tail_local_base) * 2)) - 1u) & 0xAAu)
        : 0;

    // Pass 1: Count non-zeros per SNP row directly into row_ptr[j + 1]
    #pragma omp parallel for schedule(static) if(use_ram)
    for (MKL_INT j = 0; j < M_global; ++j) {
        const unsigned char *snp_slice = base_buf + (size_t)j * snp_stride;
        row_ptr[j + 1] = count_bed_row_nnz(snp_slice, full_bytes, has_tail, tail_mask);
    }

    // Prefix sum to obtain exact CSR row offsets and total_nnz
    for (MKL_INT j = 0; j < M_global; ++j) {
        row_ptr[j + 1] += row_ptr[j];
    }
    const MKL_INT total_nnz = row_ptr[M_global];
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02b_load_plink_pass1_nnz", step_dt);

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

        raw_buf = map_full_bed(fd2, total_bed_size, bytes_per_snp, page_size, &mapped);
        close(fd2);
        if (!raw_buf) {
            free(row_ptr);
            return -4;
        }

        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;

        cur_avail_ram    = get_available_ram_bytes();
        cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    }

    if (cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] Local CSR allocation (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, csr_alloc_bytes, cur_per_rank_ram);
        free(row_ptr);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
        return -4;
    }

    MKL_INT *col_ind = (MKL_INT *)malloc(nnz_alloc_elems * sizeof(MKL_INT));
    double  *values  = (double *)malloc(nnz_alloc_elems * sizeof(double));

    if (!col_ind || !values) {
        free(row_ptr);
        free(col_ind);
        free(values);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
        return -4;
    }

    if (!use_ram && mapped != MAP_FAILED && bytes_per_snp <= (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, total_bed_size, POSIX_MADV_SEQUENTIAL);
#endif
    }

    // Pass 2: Stream sequentially into col_ind [0 .. N_local - 1] and values (no scatter/curr_pos)
    #pragma omp parallel for schedule(static) if(use_ram)
    for (MKL_INT j = 0; j < M_global; ++j) {
        const unsigned char *snp_slice = base_buf + (size_t)j * snp_stride;
        decode_bed_row(snp_slice, full_bytes, has_tail, tail_local_base, N_local, col_ind, values, row_ptr[j]);
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02c_load_plink_pass2_csr", step_dt);

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);

    *load_time   = cpu_timer_destroy(&timer);
    time_tracker_log(rank, log_dir, "02_load_plink_total", *load_time);

    *out_N_glob  = N;
    *out_N_start = N_start;
    *out_N_end   = N_end;
    *out_M_glob  = M_global;
    *out_nnz     = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values  = values;

    return 0;
}

int run_split_n_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
) {
    CPUTimer stage_timer;
    mem_tracker_log(rank, log_dir, "01_start");
    time_tracker_init(rank, log_dir);

    MKL_INT  N = 0, N_start = 0, N_end = 0, M_global = 0, local_nnz = 0;
    MKL_INT *row_ptr = NULL;
    MKL_INT *col_ind = NULL;
    double  *values  = NULL;

    int err_data = load_plink_split_n_tp(
        read_prefix, log_dir, rank, world_size,
        load_data_time, &N, &N_start, &N_end, &M_global,
        &local_nnz, &row_ptr, &col_ind, &values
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

    const MKL_INT N_local    = (N_end > N_start) ? (N_end - N_start) : 0;
    const size_t  k_nb_bytes = (N_local > 0 && num_K_nbs > 0)
        ? (size_t)N_local * (size_t)num_K_nbs * sizeof(MKL_INT)
        : 0;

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

    cpu_timer_init(&stage_timer, "Calculate split_n");
    calculate_split_n_tp(
        N, N_start, N_end, M_global, rank,
        world_size, d, n_iter, num_K_nbs,
        row_ptr, col_ind, values, log_dir,
        K_nb, block_power_time, knn_time, seed
    );
    const double calc_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_n");
    time_tracker_log(rank, log_dir, "07_calculate_split_n_total", calc_dt);

    int save_err = save_dist_mat_bin_split_n(
        save_path, log_dir, N, N_start,
        N_end, seed, d, n_iter, num_K_nbs,
        K_nb, rank, save_time
    );

    cpu_timer_init(&stage_timer, "Global NNZ Allreduce");
    MKL_INT global_nnz = 0;
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);
    const double nnz_reduce_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "08c_global_nnz_allreduce", nnz_reduce_dt);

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
