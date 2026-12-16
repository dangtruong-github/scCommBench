#define _XOPEN_SOURCE 700

#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>

#include "../kernels.h"
#include "utils.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

int load_plink_split_n(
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
    cpu_timer_init(&timer, "Load data time (mmap split_n)");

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

    const size_t bytes_per_snp  = ((size_t)N + 3) / 4;
    const size_t total_bed_size = 3 + (size_t)M_global * bytes_per_snp;

    // --- STEP 3: Open .bed, Validate Header & Size, and mmap ---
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
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < total_bed_size) {
        close(fd);
        return -5;
    }

    void *mapped = mmap(NULL, total_bed_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return -4;
    }

    // Use RANDOM advice when each SNP spans multiple OS pages to avoid faulting other ranks' pages
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;
    if (bytes_per_snp > (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_RANDOM
        posix_madvise(mapped, total_bed_size, POSIX_MADV_RANDOM);
#endif
    } else {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, total_bed_size, POSIX_MADV_SEQUENTIAL);
#endif
    }

    const unsigned char *raw_buf = (const unsigned char *)mapped + 3;

    // --- STEP 4: Build Local Row-Sliced CSR Matrix Directly from Mapped Pages ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N_local, sizeof(MKL_INT));
    if (!row_counts) {
        munmap(mapped, total_bed_size);
        return -4;
    }

    const MKL_INT b_start         = N_start / 4;
    const MKL_INT b_end           = (N_end + 3) / 4;
    const bool    has_tail        = (N_end == N) && ((N % 4) != 0);
    const MKL_INT full_bytes      = has_tail ? (b_end - b_start - 1) : (b_end - b_start);
    const MKL_INT tail_local_base = full_bytes * 4;
    MKL_INT       total_nnz       = 0;

    // Pass 1: Count non-zeros per local sample row across all M_global SNPs
    for (MKL_INT j = 0; j < M_global; ++j) {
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
    time_tracker_log(rank, log_dir, "02b_load_plink_pass1_nnz", step_dt);

    // Allocate local CSR arrays
    cpu_timer_init(&step_timer, "Load Pass 2 CSR");
    MKL_INT *row_ptr  = (MKL_INT *)malloc(((size_t)N_local + 1) * sizeof(MKL_INT));
    MKL_INT *col_ind  = (MKL_INT *)malloc((total_nnz > 0 ? (size_t)total_nnz : 1) * sizeof(MKL_INT));
    double  *values   = (double *)malloc((total_nnz > 0 ? (size_t)total_nnz : 1) * sizeof(double));
    MKL_INT *curr_pos = (MKL_INT *)malloc((size_t)N_local * sizeof(MKL_INT));

    if (!row_ptr || !col_ind || !values || !curr_pos) {
        free(row_counts);
        free(row_ptr);
        free(col_ind);
        free(values);
        free(curr_pos);
        munmap(mapped, total_bed_size);
        return -4;
    }

    row_ptr[0] = 0;
    for (MKL_INT li = 0; li < N_local; ++li) {
        row_ptr[li + 1] = row_ptr[li] + row_counts[li];
        curr_pos[li]    = row_ptr[li];
    }
    free(row_counts);

    // Pass 2: Populate global column indices [0 .. M_global - 1] and genotype values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT j = 0; j < M_global; ++j) {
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
    time_tracker_log(rank, log_dir, "02c_load_plink_pass2_csr", step_dt);

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    munmap(mapped, total_bed_size);
    free(curr_pos);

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

int run_split_n(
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

    int err_data = load_plink_split_n(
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

    const MKL_INT N_local = (N_end > N_start) ? (N_end - N_start) : 0;
    MKL_INT *K_nb = (N_local > 0)
        ? (MKL_INT *)aligned_alloc_64((size_t)N_local * (size_t)num_K_nbs * sizeof(MKL_INT))
        : NULL;

    cpu_timer_init(&stage_timer, "Calculate split_n");
    calculate_split_n(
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

    // Sum local_nnz across ranks so nnz_out matches global NNZ reported by run_split_m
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
