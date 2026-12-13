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

typedef struct {
    int      P_r;
    int      P_c;
    int      row_id;   // [0 .. P_r - 1]
    int      col_id;   // [0 .. P_c - 1]
    MPI_Comm row_comm; // P_c ranks sharing the same sample rows
    MPI_Comm col_comm; // P_r ranks sharing the same SNP columns
} Grid2D;

extern void block_power_iter_split_nm(
    const MKL_INT N_local, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U_local,
    const int col_id, MPI_Comm row_comm,
    MPI_Comm col_comm, unsigned int random_state
);

extern void knn_extract_split_nm(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT sub_start_off,
    const MKL_INT sub_end_off, const int d,
    const MKL_INT num_K_nbs, const char *log_dir,
    const double *U_local, MKL_INT *K_nbs_sub,
    const Grid2D *grid
);

extern int save_dist_mat_bin_split_nm(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT global_sub_start,
    const MKL_INT N_sub, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb_sub,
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
 * Selects P_r x P_c = world_size minimizing (N / P_r + M / P_c)
 * to balance row and column AllReduce communication volumes.
 */
static void choose_2d_grid_dims(
    const int world_size, const MKL_INT N, const MKL_INT M,
    int *out_Pr, int *out_Pc
) {
    int best_Pr = 1;
    int best_Pc = world_size;
    double best_cost = (double)N + (double)M / (double)world_size;

    for (int pr = 1; pr * pr <= world_size; ++pr) {
        if (world_size % pr != 0) continue;
        int pc = world_size / pr;

        double cost_a = (double)N / (double)pr + (double)M / (double)pc;
        if (cost_a < best_cost) {
            best_cost = cost_a;
            best_Pr   = pr;
            best_Pc   = pc;
        }

        double cost_b = (double)N / (double)pc + (double)M / (double)pr;
        if (cost_b < best_cost) {
            best_cost = cost_b;
            best_Pr   = pc;
            best_Pc   = pr;
        }
    }

    *out_Pr = best_Pr;
    *out_Pc = best_Pc;
}

/**
 * Initializes 2D process grid communicators (row_comm of size P_c, col_comm of size P_r).
 */
static void init_2d_grid(
    const int rank, const int world_size,
    const MKL_INT N, const MKL_INT M,
    Grid2D *grid
) {
    choose_2d_grid_dims(world_size, N, M, &grid->P_r, &grid->P_c);
    grid->row_id = rank / grid->P_c;
    grid->col_id = rank % grid->P_c;

    MPI_Comm_split(MPI_COMM_WORLD, grid->row_id, grid->col_id, &grid->row_comm);
    MPI_Comm_split(MPI_COMM_WORLD, grid->col_id, grid->row_id, &grid->col_comm);
}

static void free_2d_grid(Grid2D *grid) {
    if (grid->row_comm != MPI_COMM_NULL) MPI_Comm_free(&grid->row_comm);
    if (grid->col_comm != MPI_COMM_NULL) MPI_Comm_free(&grid->col_comm);
}

/**
 * Partitions N samples across P_r row groups aligned to 4-sample (.bed byte)
 * boundaries so every row group starts at bit 0 of byte (N_start / 4).
 */
static void get_row_range_4aligned(
    const MKL_INT N, const int row_id, const int P_r,
    MKL_INT *N_start, MKL_INT *N_end
) {
    if (N <= 0 || P_r <= 0) {
        *N_start = 0;
        *N_end   = 0;
        return;
    }

    const MKL_INT num_blocks  = (N + 3) / 4;
    const MKL_INT base_blocks = num_blocks / P_r;
    const MKL_INT rem_blocks  = num_blocks % P_r;

    const MKL_INT b_start = (MKL_INT)row_id * base_blocks +
                            ((MKL_INT)row_id < rem_blocks ? (MKL_INT)row_id : rem_blocks);
    const MKL_INT b_end   = b_start + base_blocks +
                            ((MKL_INT)row_id < rem_blocks ? 1 : 0);

    MKL_INT s = b_start * 4;
    MKL_INT e = b_end * 4;
    if (s > N) s = N;
    if (e > N) e = N;

    *N_start = s;
    *N_end   = e;
}

/**
 * Contiguous 1D range partitioning for elements [0, total) across num_parts.
 */
static void get_contiguous_range(
    const MKL_INT total, const int part_id, const int num_parts,
    MKL_INT *start, MKL_INT *end
) {
    if (total <= 0 || num_parts <= 0) {
        *start = 0;
        *end   = 0;
        return;
    }

    const MKL_INT base = total / num_parts;
    const MKL_INT rem  = total % num_parts;

    *start = (MKL_INT)part_id * base + ((MKL_INT)part_id < rem ? (MKL_INT)part_id : rem);
    *end   = *start + base + ((MKL_INT)part_id < rem ? 1 : 0);
}

/**
 * Populates heap_buf (M_local * slice_bytes) with each local SNP's
 * 4-sample-aligned byte slice [b_start, b_end) via pread. Returns 1 on success.
 */
static int pread_2d_tile_to_heap(
    const int fd,
    unsigned char *heap_buf,
    const off_t col_byte_offset,
    const MKL_INT M_local,
    const size_t bytes_per_snp,
    const size_t b_start,
    const size_t slice_bytes
) {
    const size_t tile_bytes = (size_t)M_local * slice_bytes;

    // Contiguous read when each tile's row slice spans the full SNP record
    if (slice_bytes == bytes_per_snp) {
        size_t total_read = 0;
        while (total_read < tile_bytes) {
            ssize_t r = pread(
                fd, heap_buf + total_read,
                tile_bytes - total_read,
                col_byte_offset + (off_t)total_read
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
        if (snps_per_chunk > M_local) snps_per_chunk = M_local;

        unsigned char *stage_buf = (unsigned char *)malloc((size_t)snps_per_chunk * bytes_per_snp);
        if (stage_buf) {
            for (MKL_INT j0 = 0; j0 < M_local; j0 += snps_per_chunk) {
                const MKL_INT cnt         = (j0 + snps_per_chunk < M_local) ? snps_per_chunk : (M_local - j0);
                const size_t  chunk_bytes = (size_t)cnt * bytes_per_snp;
                const off_t   chunk_off   = col_byte_offset + (off_t)j0 * (off_t)bytes_per_snp;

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
    for (MKL_INT j = 0; j < M_local; ++j) {
        const off_t    snp_off  = col_byte_offset + (off_t)j * (off_t)bytes_per_snp + (off_t)b_start;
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

int load_plink_split_nm_adapt(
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
    cpu_timer_init(&timer, "Load data time (adaptive split_nm)");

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

    // --- Synchronize RAM measurement across ranks before any large alloc ---
    MPI_Barrier(MPI_COMM_WORLD);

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

    const size_t bytes_per_snp  = ((size_t)N + 3) / 4;
    const off_t  byte_offset    = 3 + (off_t)j_start * (off_t)bytes_per_snp;
    const size_t col_span_bytes = (size_t)M_local * bytes_per_snp;

    // --- STEP 2: Open .bed, Validate Header & Size, and Select RAM vs mmap ---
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
    if (fstat(fd, &st) != 0 || st.st_size < byte_offset + (off_t)col_span_bytes) {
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
    const size_t  tile_bytes  = (size_t)M_local * slice_bytes;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    unsigned char       *heap_buf   = NULL;
    void                *mapped     = MAP_FAILED;
    size_t               map_len    = 0;
    const unsigned char *raw_buf    = NULL;
    const unsigned char *base_buf   = NULL;
    size_t               snp_stride = bytes_per_snp;
    int                  use_ram    = (safe_ram_budget > 0 && tile_bytes <= safe_ram_budget);

    if (use_ram) {
        heap_buf = (unsigned char *)malloc(tile_bytes);
        if (heap_buf) {
            if (pread_2d_tile_to_heap(fd, heap_buf, byte_offset, M_local, bytes_per_snp, (size_t)b_start, slice_bytes)) {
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
        const off_t  page_mask      = ~(off_t)(page_size - 1);
        const off_t  aligned_offset = byte_offset & page_mask;
        const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
        map_len                     = col_span_bytes + page_delta;

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
        if (mapped == MAP_FAILED) {
            close(fd);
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

        raw_buf    = (const unsigned char *)mapped + page_delta;
        base_buf   = raw_buf + (size_t)b_start;
        snp_stride = bytes_per_snp;
    }
    close(fd);

    // --- STEP 3: Build Local (N_local x M_local) CSR ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ (2D)");
    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N_local, sizeof(MKL_INT));
    if (!row_counts) {
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        return -4;
    }

    const bool    has_tail        = (N_end == N) && ((N % 4) != 0);
    const MKL_INT full_bytes      = has_tail ? (b_end - b_start - 1) : (b_end - b_start);
    const MKL_INT tail_local_base = full_bytes * 4;
    MKL_INT       total_nnz       = 0;

    // Pass 1: Count non-zeros per local row across local columns [0 .. M_local - 1]
    for (MKL_INT j = 0; j < M_local; ++j) {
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
    time_tracker_log(rank, log_dir, "02a_load_plink_pass1_nnz", step_dt);

    // Check per-rank node RAM budget before allocating CSR arrays + scratch cursor
    cpu_timer_init(&step_timer, "Load Pass 2 CSR (2D)");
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

        const off_t  page_mask      = ~(off_t)(page_size - 1);
        const off_t  aligned_offset = byte_offset & page_mask;
        const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
        map_len                     = col_span_bytes + page_delta;

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd2, aligned_offset);
        close(fd2);
        if (mapped == MAP_FAILED) { free(row_counts); return -4; }

        if (bytes_per_snp > (size_t)(2 * page_size)) {
#ifdef POSIX_MADV_RANDOM
            posix_madvise(mapped, map_len, POSIX_MADV_RANDOM);
#endif
        } else {
#ifdef POSIX_MADV_SEQUENTIAL
            posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
        }

        raw_buf    = (const unsigned char *)mapped + page_delta;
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
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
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
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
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
        posix_madvise(mapped, map_len, POSIX_MADV_SEQUENTIAL);
#endif
    }

    // Pass 2: Populate local column indices [0 .. M_local - 1] and genotype values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    for (MKL_INT j = 0; j < M_local; ++j) {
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
    time_tracker_log(rank, log_dir, "02b_load_plink_pass2_csr", step_dt);

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, map_len);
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

int run_split_nm_adapt(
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

    // 2. Load 2D (N_local x M_local) CSR tile via adaptive RAM cache / .bed mmap
    MKL_INT  N_start = 0, N_end = 0, M_local = 0, local_nnz = 0;
    MKL_INT *row_ptr = NULL;
    MKL_INT *col_ind = NULL;
    double  *values  = NULL;

    int err_data = load_plink_split_nm_adapt(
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

    mem_tracker_log(rank, log_dir, "07_after_knn_split_nm_adapt");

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
