#define _XOPEN_SOURCE 700

#include "kernels.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern void calculate_naive_seq(
    const MKL_INT N, const MKL_INT M, const int d,
    const int n_iter, const MKL_INT num_K_nbs,
    const MKL_INT *row_ptr, const MKL_INT *col_ind,
    const double *values, const char *log_dir,
    MKL_INT *K_nb, double *block_power_time,
    double *knn_time, const unsigned int seed
);

extern int save_dist_mat_bin_naive_seq(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    double *save_time
);

int load_plink_naive_seq_adapt(
    const char *prefix, const char *log_dir,
    double *load_time, MKL_INT *out_N,
    MKL_INT *out_M, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time (adaptive naive_seq)");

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

int run_naive_seq_adapt(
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

    int err_data = load_plink_naive_seq_adapt(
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

    mem_tracker_log(rank, log_dir, "07_after_calculate_naive_seq_adapt");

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