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

int load_plink_split_nm(
    const char *prefix, const char *log_dir,
    const Grid2D *grid, const MKL_INT N,
    const MKL_INT M_global, double *load_time,
    MKL_INT *out_N_start, MKL_INT *out_N_end,
    MKL_INT *out_M_local, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values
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
    const int rank, double *save_time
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
        read_prefix, log_dir, &grid, N,
        M_global, load_data_time, &N_start,
        &N_end, &M_local, &local_nnz,
        &row_ptr, &col_ind, &values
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
        N_local, M_local, d, n_iter,
        row_ptr, col_ind, values, log_dir,
        D_local, grid.col_id, grid.row_comm,
        grid.col_comm, seed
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
        seed, d, n_iter, num_K_nbs, K_nb_sub, rank, save_time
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
