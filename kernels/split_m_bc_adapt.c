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

#define BC_TARGET_BLOCK_BYTES 65536ULL // 64 KB (16 x 4 KB pages) per cyclic block
#define BC_MIN_BLOCKS_PER_RANK 16      // Ensure enough blocks per rank for NNZ mixing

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
 * Chooses a deterministic block size B (in SNPs) so each cyclic block spans
 * at least one OS page (and ~64 KB when M_global is large enough) while leaving
 * enough blocks for balanced round-robin mixing across world_size ranks.
 */
static MKL_INT choose_bc_block_size(
    const MKL_INT M_global,
    const size_t bytes_per_snp,
    const int world_size,
    const long page_size
) {
    if (M_global <= 0 || bytes_per_snp == 0 || world_size <= 0) return 1;

    const size_t p_size       = (page_size > 0) ? (size_t)page_size : 4096ULL;
    const size_t min_page_snp = (p_size + bytes_per_snp - 1ULL) / bytes_per_snp;
    size_t       target_snps  = (BC_TARGET_BLOCK_BYTES + bytes_per_snp - 1ULL) / bytes_per_snp;

    if (target_snps < min_page_snp) {
        target_snps = min_page_snp;
    }

    MKL_INT block_size = (MKL_INT)target_snps;
    MKL_INT max_block  = M_global / ((MKL_INT)world_size * BC_MIN_BLOCKS_PER_RANK);
    if (max_block < 1) max_block = 1;

    if (block_size > max_block) block_size = max_block;
    if (block_size < 1) block_size = 1;

    return block_size;
}

/**
 * Computes the exact number of local SNPs assigned to `rank` under a
 * block-cyclic distribution with block size `block_size`.
 */
static MKL_INT count_local_snps_bc(
    const MKL_INT M_global,
    const MKL_INT block_size,
    const int rank,
    const int world_size
) {
    if (M_global <= 0 || block_size <= 0 || rank < 0 || rank >= world_size) return 0;

    const MKL_INT num_blocks  = (M_global + block_size - 1) / block_size;
    const MKL_INT full_cycles = num_blocks / world_size;
    const MKL_INT rem_blocks  = num_blocks % world_size;

    const MKL_INT my_blocks = full_cycles + (rank < rem_blocks ? 1 : 0);
    if (my_blocks == 0) return 0;

    const MKL_INT last_b     = num_blocks - 1;
    const int     last_owner = (int)(last_b % world_size);
    const MKL_INT last_len   = M_global - last_b * block_size;

    if (rank == last_owner) {
        return (my_blocks - 1) * block_size + last_len;
    }
    return my_blocks * block_size;
}

/**
 * Loads a block-cyclic column partition of PLINK .bed into local CSR arrays
 * (N x M_local) with local column indices [0 .. M_local - 1], caching owned
 * blocks in heap RAM when within the per-rank RAM budget and falling back to
 * page-aligned mmap otherwise.
 */
int load_plink_split_m_bc_adapt(
    const char *prefix, const char *log_dir,
    const int rank, const int world_size,
    double *load_time, MKL_INT *out_N,
    MKL_INT *out_M_local, MKL_INT *out_M_glob,
    MKL_INT *out_nnz, MKL_INT **out_row_ptr,
    MKL_INT **out_col_ind, double **out_values
) {
    CPUTimer timer, step_timer;
    double   step_dt = 0.0;
    cpu_timer_init(&timer, "Load data time (adaptive block-cyclic)");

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

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    const size_t  bytes_per_snp = ((size_t)N + 3) / 4;
    const MKL_INT block_size    = choose_bc_block_size(M_global, bytes_per_snp, world_size, page_size);
    const MKL_INT num_blocks    = (M_global + block_size - 1) / block_size;
    const MKL_INT M_local       = count_local_snps_bc(M_global, block_size, rank, world_size);

    // Handle ranks with 0 assigned blocks (when num_blocks < world_size)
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

    // --- STEP 2: Compute Tight Bounding SNP Span [first_snp, last_snp_end) & Local Bytes ---
    const MKL_INT first_b      = (MKL_INT)rank;
    const MKL_INT my_blocks    = (num_blocks / world_size) + (rank < (num_blocks % world_size) ? 1 : 0);
    const MKL_INT last_b       = first_b + (my_blocks - 1) * (MKL_INT)world_size;
    const MKL_INT first_snp    = first_b * block_size;
    const MKL_INT last_snp_end = ((last_b + 1) * block_size < M_global)
        ? ((last_b + 1) * block_size)
        : M_global;

    const off_t  byte_offset = 3 + (off_t)first_snp * (off_t)bytes_per_snp;
    const size_t span_bytes  = (size_t)(last_snp_end - first_snp) * bytes_per_snp;
    const size_t local_bytes = (size_t)M_local * bytes_per_snp;

    // --- STEP 3: Open .bed, Validate Header & Bounds, and Select RAM vs mmap ---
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
    if (fstat(fd, &st) != 0 || st.st_size < byte_offset + (off_t)span_bytes) {
        close(fd);
        return -5;
    }

    // --- Synchronize RAM measurement across ranks before any large alloc ---
    if (num_blocks >= (MKL_INT)world_size) {
        MPI_Barrier(MPI_COMM_WORLD);
    }
    const int    local_ranks      = get_local_node_ranks();
    const size_t avail_ram        = get_available_ram_bytes();
    const size_t per_rank_ram     = (avail_ram > 0) ? (avail_ram / (size_t)local_ranks) : 0;
    const size_t row_counts_bytes = (size_t)N * sizeof(MKL_INT);

    if (per_rank_ram > 0 && row_counts_bytes > per_rank_ram) {
        fprintf(stderr, "[Rank %d] row_counts (%zu bytes) exceeds per-rank RAM (%zu bytes)\n",
                rank, row_counts_bytes, per_rank_ram);
        close(fd);
        return -4;
    }

    const size_t safe_ram_budget = (per_rank_ram > row_counts_bytes)
        ? (size_t)((double)(per_rank_ram - row_counts_bytes) * 0.75)
        : 0;

    unsigned char       *heap_buf = NULL;
    void                *mapped   = MAP_FAILED;
    size_t               map_len  = 0;
    const unsigned char *raw_buf  = NULL;
    int                  use_ram  = (safe_ram_budget > 0 && local_bytes <= safe_ram_budget);

    if (use_ram) {
        heap_buf = (unsigned char *)malloc(local_bytes);
        if (heap_buf) {
            size_t heap_offset = 0;
            for (MKL_INT b = first_b; b < num_blocks && use_ram; b += (MKL_INT)world_size) {
                const MKL_INT j_start     = b * block_size;
                const MKL_INT j_end       = (j_start + block_size < M_global) ? (j_start + block_size) : M_global;
                const size_t  block_bytes = (size_t)(j_end - j_start) * bytes_per_snp;
                const off_t   block_off   = 3 + (off_t)j_start * (off_t)bytes_per_snp;

                size_t block_read = 0;
                while (block_read < block_bytes) {
                    ssize_t r = pread(fd, heap_buf + heap_offset + block_read,
                                      block_bytes - block_read,
                                      block_off + (off_t)block_read);
                    if (r <= 0) {
                        free(heap_buf);
                        heap_buf = NULL;
                        use_ram  = 0;
                        break;
                    }
                    block_read += (size_t)r;
                }
                heap_offset += block_bytes;
            }
        } else {
            use_ram = 0;
        }
    }

    if (!use_ram) {
        const off_t  page_mask      = ~(off_t)(page_size - 1);
        const off_t  aligned_offset = byte_offset & page_mask;
        const size_t page_delta     = (size_t)(byte_offset - aligned_offset);
        map_len                     = span_bytes + page_delta;

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, aligned_offset);
        if (mapped == MAP_FAILED) {
            close(fd);
            return -4;
        }
        // Avoid kernel read-ahead into unowned interleaved blocks; prefetch owned blocks explicitly
#ifdef POSIX_MADV_RANDOM
        posix_madvise(mapped, map_len, POSIX_MADV_RANDOM);
#endif
        raw_buf = (const unsigned char *)mapped + page_delta;
    }
    close(fd);

    // --- STEP 4: Build Local CSR Matrix Across Cyclic Blocks ---
    cpu_timer_init(&step_timer, "Load Pass 1 NNZ");
    MKL_INT *row_counts = (MKL_INT *)calloc((size_t)N, sizeof(MKL_INT));
    if (!row_counts) {
        if (heap_buf) free(heap_buf);
        if (mapped != MAP_FAILED) munmap(mapped, map_len);
        return -4;
    }

    const MKL_INT full_bytes = N / 4;
    const MKL_INT tail_base  = full_bytes * 4;
    MKL_INT       total_nnz  = 0;

    // Pass 1: Count non-zeros per sample row
    if (use_ram) {
        for (MKL_INT j = 0; j < M_local; ++j) {
            const unsigned char *snp_ptr = heap_buf + (size_t)j * bytes_per_snp;

            for (MKL_INT byte_idx = 0; byte_idx < full_bytes; ++byte_idx) {
                uint8_t byte = snp_ptr[byte_idx];
                MKL_INT i    = byte_idx * 4;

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
    } else {
        for (MKL_INT b = first_b; b < num_blocks; b += (MKL_INT)world_size) {
            const MKL_INT j_start = b * block_size;
            const MKL_INT j_end   = (j_start + block_size < M_global) ? (j_start + block_size) : M_global;
            const MKL_INT b_len   = j_end - j_start;

            const unsigned char *block_ptr = raw_buf + (size_t)(j_start - first_snp) * bytes_per_snp;

#ifdef POSIX_MADV_WILLNEED
            MKL_INT next_b = b + (MKL_INT)world_size;
            if (next_b < num_blocks) {
                MKL_INT nj_start = next_b * block_size;
                MKL_INT nj_end   = (nj_start + block_size < M_global) ? (nj_start + block_size) : M_global;
                advise_mmap_range(
                    raw_buf + (size_t)(nj_start - first_snp) * bytes_per_snp,
                    (size_t)(nj_end - nj_start) * bytes_per_snp,
                    POSIX_MADV_WILLNEED
                );
            }
#endif

            for (MKL_INT bj = 0; bj < b_len; ++bj) {
                const unsigned char *snp_ptr = block_ptr + (size_t)bj * bytes_per_snp;

                for (MKL_INT byte_idx = 0; byte_idx < full_bytes; ++byte_idx) {
                    uint8_t byte = snp_ptr[byte_idx];
                    MKL_INT i    = byte_idx * 4;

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
        map_len                     = span_bytes + page_delta;

        mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd2, aligned_offset);
        close(fd2);
        if (mapped == MAP_FAILED) { free(row_counts); return -4; }

#ifdef POSIX_MADV_RANDOM
        posix_madvise(mapped, map_len, POSIX_MADV_RANDOM);
#endif
        raw_buf = (const unsigned char *)mapped + page_delta;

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
        return -4;
    }

    row_ptr[0] = 0;
    for (MKL_INT i = 0; i < N; ++i) {
        row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        curr_pos[i]    = row_ptr[i];
    }
    free(row_counts);

    // Pass 2: Populate contiguous local column indices [0 .. M_local - 1] and values
    static const double GENO_LUT[4] = {0.0, 0.0, 1.0, 2.0};

    if (use_ram) {
        for (MKL_INT j = 0; j < M_local; ++j) {
            const unsigned char *snp_ptr = heap_buf + (size_t)j * bytes_per_snp;

            for (MKL_INT byte_idx = 0; byte_idx < full_bytes; ++byte_idx) {
                uint8_t byte = snp_ptr[byte_idx];
                MKL_INT i    = byte_idx * 4;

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
    } else {
        MKL_INT local_j = 0;

        for (MKL_INT b = first_b; b < num_blocks; b += (MKL_INT)world_size) {
            const MKL_INT j_start = b * block_size;
            const MKL_INT j_end   = (j_start + block_size < M_global) ? (j_start + block_size) : M_global;
            const MKL_INT b_len   = j_end - j_start;

            const unsigned char *block_ptr = raw_buf + (size_t)(j_start - first_snp) * bytes_per_snp;

#ifdef POSIX_MADV_WILLNEED
            MKL_INT next_b = b + (MKL_INT)world_size;
            if (next_b < num_blocks) {
                MKL_INT nj_start = next_b * block_size;
                MKL_INT nj_end   = (nj_start + block_size < M_global) ? (nj_start + block_size) : M_global;
                advise_mmap_range(
                    raw_buf + (size_t)(nj_start - first_snp) * bytes_per_snp,
                    (size_t)(nj_end - nj_start) * bytes_per_snp,
                    POSIX_MADV_WILLNEED
                );
            }
#endif

            for (MKL_INT bj = 0; bj < b_len; ++bj, ++local_j) {
                const unsigned char *snp_ptr = block_ptr + (size_t)bj * bytes_per_snp;

                for (MKL_INT byte_idx = 0; byte_idx < full_bytes; ++byte_idx) {
                    uint8_t byte = snp_ptr[byte_idx];
                    MKL_INT i    = byte_idx * 4;

                    uint8_t b0 = byte & 0x03;
                    uint8_t b1 = (byte >> 2) & 0x03;
                    uint8_t b2 = (byte >> 4) & 0x03;
                    uint8_t b3 = (byte >> 6) & 0x03;

                    if (b0 & 0x02) {
                        MKL_INT idx  = curr_pos[i]++;
                        col_ind[idx] = local_j;
                        values[idx]  = GENO_LUT[b0];
                    }
                    if (b1 & 0x02) {
                        MKL_INT idx  = curr_pos[i + 1]++;
                        col_ind[idx] = local_j;
                        values[idx]  = GENO_LUT[b1];
                    }
                    if (b2 & 0x02) {
                        MKL_INT idx  = curr_pos[i + 2]++;
                        col_ind[idx] = local_j;
                        values[idx]  = GENO_LUT[b2];
                    }
                    if (b3 & 0x02) {
                        MKL_INT idx  = curr_pos[i + 3]++;
                        col_ind[idx] = local_j;
                        values[idx]  = GENO_LUT[b3];
                    }
                }

                if (tail_base < N) {
                    uint8_t last_byte = snp_ptr[full_bytes];
                    for (MKL_INT i = tail_base; i < N; ++i) {
                        uint8_t bits = (last_byte >> ((i - tail_base) * 2)) & 0x03;
                        if (bits & 0x02) {
                            MKL_INT idx  = curr_pos[i]++;
                            col_ind[idx] = local_j;
                            values[idx]  = GENO_LUT[bits];
                        }
                    }
                }
            }

#ifdef POSIX_MADV_DONTNEED
            advise_mmap_range(block_ptr, (size_t)b_len * bytes_per_snp, POSIX_MADV_DONTNEED);
#endif
        }
    }
    step_dt = cpu_timer_destroy(&step_timer);
    time_tracker_log(rank, log_dir, "02c_load_plink_pass2_csr", step_dt);

    mem_tracker_log(rank, log_dir, "02_load_plink_before_munmap");
    if (heap_buf) free(heap_buf);
    if (mapped != MAP_FAILED) munmap(mapped, map_len);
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

int run_split_m_bc_adapt(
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

    int err_data = load_plink_split_m_bc_adapt(
        read_prefix, log_dir, rank, world_size,
        load_data_time, &N, &M_local, &M_global,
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

    // Report NNZ balance achieved by block-cyclic distribution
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
        printf("Block-cyclic partition: min_nnz=%lld, max_nnz=%lld, max/mean=%.3f\n",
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

    cpu_timer_init(&stage_timer, "Calculate split_m_bc_adapt");
    calculate_split_m(
        N, M_local, M_global, rank, world_size, d,
        n_iter, num_K_nbs, row_ptr, col_ind, values,
        log_dir, K_nb, block_power_time, knn_time, seed
    );
    stage_dt = cpu_timer_destroy(&stage_timer);

    mem_tracker_log(rank, log_dir, "07_after_calculate_split_m_bc_adapt");
    time_tracker_log(rank, log_dir, "07_calculate_split_m_bc_adapt_total", stage_dt);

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
