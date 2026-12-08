#define _XOPEN_SOURCE 700

#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>

#include "kernels.h"
#include "split_m_utils.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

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

int load_plink_split_m(
    const char *prefix, const char *log_dir,
    const int rank, const int world_size,
    double *load_time, MKL_INT *out_N,
    MKL_INT *out_M_local, MKL_INT *out_M_glob,
    MKL_INT *out_nnz, MKL_INT **out_row_ptr,
    MKL_INT **out_col_ind, double **out_values,
    bool print_time
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time (mmap)");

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
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    const int    local_ranks  = get_local_node_ranks();
    const size_t avail_ram    = get_available_ram_bytes();
    const size_t per_rank_ram = avail_ram / (size_t)local_ranks;

    const size_t row_counts_bytes = (size_t)N * sizeof(MKL_INT);
    if (avail_ram > 0 && row_counts_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] row_counts (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, row_counts_bytes, per_rank_ram);
        munmap(mapped, map_len);
        return -4;
    }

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
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02b_load_plink_pass1_nnz", step_dt);

    // Check per-rank node RAM budget before allocating CSR arrays + scratch cursor
    cpu_timer_init(&step_timer, "Load Pass 2 CSR");
    const size_t nnz_alloc_elems = (total_nnz > 0) ? (size_t)total_nnz : 1;
    const size_t csr_alloc_bytes =
        ((size_t)N + 1) * sizeof(MKL_INT) +
        nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double)) +
        (size_t)N * sizeof(MKL_INT);

    const size_t cur_avail_ram    = get_available_ram_bytes();
    const size_t cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    if (cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] Local CSR allocation (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, csr_alloc_bytes, cur_per_rank_ram);
        free(row_counts);
        munmap(mapped, map_len);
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
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02c_load_plink_pass2_csr", step_dt);

    // Release mapped pages and scratch array
    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    munmap(mapped, map_len);
    free(curr_pos);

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

int run_split_m(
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

    int err_data = load_plink_split_m(
        read_prefix, log_dir, rank, world_size,
        load_data_time, &N, &M_local,
        &M_global, &local_nnz, &row_ptr,
        &col_ind, &values, rank == 0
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

    cpu_timer_init(&stage_timer, "Calculate split_m");
    calculate_split_m(
        N, M_local, M_global, rank, world_size,
        d, n_iter, num_K_nbs, row_ptr, col_ind,
        values, log_dir, K_nb, block_power_time,
        knn_time, rank == 0, seed
    );
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_m");
    time_tracker_log(rank, log_dir, "07_calculate_split_m_total", stage_dt);

    int save_err = save_dist_mat_bin_split_m(
        save_path, log_dir, N, seed, d, n_iter,
        num_K_nbs, K_nb, rank, world_size,
        save_time, rank == 0
    );

    cpu_timer_init(&stage_timer, "Global NNZ Allreduce");
    MKL_INT global_nnz = 0;
    MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_MKL_INT, MPI_SUM, MPI_COMM_WORLD);
    stage_dt = cpu_timer_destroy(&stage_timer);
    time_tracker_log(rank, log_dir, "08c_global_nnz_allreduce", stage_dt);

    // 5. Memory Cleanup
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
