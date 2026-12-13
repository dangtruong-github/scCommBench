#define _XOPEN_SOURCE 700

#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>

#include "kernels.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

extern void get_start_end_4aligned(
    const MKL_INT N, const int rank, const int world_size,
    MKL_INT *N_start, MKL_INT *N_end
);

extern void calculate_split_n(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT M_global,
    const int rank, const int world_size,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, MKL_INT *K_nb,
    double *block_power_time, double *knn_time,
    const unsigned int seed
);

extern int save_dist_mat_bin_split_n(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    const int rank, double *save_time
);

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
                const MKL_INT cnt         = (j0 + snps_per_chunk < M_global) ? snps_per_chunk : (M_global - j0);
                const size_t  chunk_bytes = (size_t)cnt * bytes_per_snp;
                const off_t   chunk_off   = (off_t)3 + (off_t)j0 * (off_t)bytes_per_snp;

                size_t chunk_read = 0;
                while (chunk_read < chunk_bytes) {
                    ssize_t r = pread(
                        fd, stage_buf + chunk_read,
                        chunk_bytes - chunk_read,
                        chunk_off + (off_t)chunk_read
                    );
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
            if (r <= 0) return 0;
            snp_read += (size_t)r;
        }
    }
    return 1;
}

int load_plink_split_n_adapt(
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
    cpu_timer_init(&timer, "Load data time (adaptive split_n)");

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

    const size_t bytes_per_snp  = ((size_t)N + 3) / 4;
    const size_t total_bed_size = 3 + (size_t)M_global * bytes_per_snp;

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
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < total_bed_size) {
        close(fd);
        return -5;
    }

    const int    local_ranks      = get_local_node_ranks();
    const size_t avail_ram        = get_available_ram_bytes();
    const size_t per_rank_ram     = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;
    const size_t row_counts_bytes = (size_t)N_local * sizeof(MKL_INT);

    if (per_rank_ram > 0 && row_counts_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] row_counts (%zu bytes) exceeds per-rank RAM (%zu bytes)\n",
                rank, row_counts_bytes, per_rank_ram);
        close(fd);
        return -4;
    }

    const size_t safe_ram_budget = (per_rank_ram > row_counts_bytes)
        ? (size_t)((double)(per_rank_ram - row_counts_bytes) * 0.75)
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
        mapped = mmap(NULL, total_bed_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            close(fd);
            return -4;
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

        raw_buf    = (const unsigned char *)mapped + 3;
        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;
    }
    close(fd);

    // --- STEP 4: Build Local Row-Sliced CSR Matrix ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N_local, sizeof(MKL_INT));
    if (!row_counts) {
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
        return -4;
    }

    const bool    has_tail        = (N_end == N) && ((N % 4) != 0);
    const MKL_INT full_bytes      = has_tail ? (b_end - b_start - 1) : (b_end - b_start);
    const MKL_INT tail_local_base = full_bytes * 4;
    MKL_INT       total_nnz       = 0;

    // Pass 1: Count non-zeros per local sample row across all M_global SNPs
    for (MKL_INT j = 0; j < M_global; ++j) {
        const unsigned char *snp_slice = base_buf + (size_t)j * snp_stride;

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

    // Check per-rank node RAM budget before allocating CSR arrays + scratch cursor
    cpu_timer_init(&step_timer, "Load Pass 2 CSR");
    const size_t nnz_alloc_elems = (total_nnz > 0) ? (size_t)total_nnz : 1;
    const size_t csr_alloc_bytes =
        ((size_t)N_local + 1) * sizeof(MKL_INT) +
        nnz_alloc_elems * (sizeof(MKL_INT) + sizeof(double)) +
        (size_t)N_local * sizeof(MKL_INT);

    size_t cur_avail_ram    = get_available_ram_bytes();
    size_t cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;

    // If holding heap_buf leaves too little RAM for CSR, drop cache & fallback to mmap
    if (heap_buf && cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        free(heap_buf);
        heap_buf = NULL;
        use_ram  = 0;

        int fd2 = open(path_buf, O_RDONLY);
        if (fd2 < 0) { free(row_counts); return -2; }

        mapped = mmap(NULL, total_bed_size, PROT_READ, MAP_PRIVATE, fd2, 0);
        close(fd2);
        if (mapped == MAP_FAILED) { free(row_counts); return -4; }

        if (bytes_per_snp > (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_RANDOM
            posix_madvise(mapped, total_bed_size, POSIX_MADV_RANDOM);
#endif
        } else {
#ifdef POSIX_MADV_SEQUENTIAL
            posix_madvise(mapped, total_bed_size, POSIX_MADV_SEQUENTIAL);
#endif
        }

        raw_buf    = (const unsigned char *)mapped + 3;
        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;

        cur_avail_ram    = get_available_ram_bytes();
        cur_per_rank_ram = cur_avail_ram / (size_t)local_ranks;
    }

    if (cur_avail_ram > 0 && csr_alloc_bytes > cur_per_rank_ram) {
        fprintf(stderr, "[Rank %d] Local CSR allocation (%zu bytes) exceeds per-rank available RAM (%zu bytes)\n",
                rank, csr_alloc_bytes, cur_per_rank_ram);
        free(row_counts);
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
        return -4;
    }

    // Allocate local CSR arrays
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
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
        return -4;
    }

    row_ptr[0] = 0;
    for (MKL_INT li = 0; li < N_local; ++li) {
        row_ptr[li + 1] = row_ptr[li] + row_counts[li];
        curr_pos[li]    = row_ptr[li];
    }
    free(row_counts);

    if (!use_ram && mapped != MAP_FAILED && bytes_per_snp <= (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_SEQUENTIAL
        posix_madvise(mapped, total_bed_size, POSIX_MADV_SEQUENTIAL);
#endif
    }

    // Pass 2: Populate global column indices [0 .. M_global - 1] and genotype values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT j = 0; j < M_global; ++j) {
        const unsigned char *snp_slice = base_buf + (size_t)j * snp_stride;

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
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, total_bed_size);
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

int run_split_n_adapt(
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

    int err_data = load_plink_split_n_adapt(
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

    cpu_timer_init(&stage_timer, "Calculate split_n_adapt");
    calculate_split_n(
        N, N_start, N_end, M_global, rank,
        world_size, d, n_iter, num_K_nbs,
        row_ptr, col_ind, values, log_dir,
        K_nb, block_power_time, knn_time, seed
    );
    const double calc_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_n_adapt");
    time_tracker_log(rank, log_dir, "07_calculate_split_n_adapt_total", calc_dt);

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
