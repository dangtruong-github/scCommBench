#define _XOPEN_SOURCE 700

#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>

#include "kernels.h"

// Helper to count lines in a text file (.fam / .bim / .bin)
static MKL_INT count_file_lines(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;

    MKL_INT lines = 0;
    int ch;
    int last_ch = '\n';
    
    while ((ch = fgetc(fp)) != EOF) {
        if (ch == '\n') {
            lines++;
        }
        last_ch = ch;
    }
    
    // Handle files that don't end with a trailing newline
    if (last_ch != '\n' && lines >= 0) {
        lines++;
    }

    fclose(fp);
    return lines;
}

int load_plink_partition_mpi(
    const char *prefix, const int rank,
    const int world_size, double *load_time,
    MKL_INT *out_N, MKL_INT *out_M_local,
    MKL_INT *out_M_glob, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values, bool print_time
) {
    CPUTimer timer;
    cpu_timer_init(&timer, "Load data time", print_time);

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    // --- STEP 1: Parse global N and M on Rank 0 ---
    if (rank == 0) {
        snprintf(path_buf, sizeof(path_buf), "%s.fam", prefix);
        N = count_file_lines(path_buf);

        snprintf(path_buf, sizeof(path_buf), "%s.bim", prefix);
        M_global = count_file_lines(path_buf);
    }

    // Broadcast global dimensions to all ranks
    MPI_Bcast(&N, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M_global, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);

    if (N <= 0 || M_global <= 0) return -1;

    // --- STEP 2: Compute Column Range per Node ---
    MKL_INT base_M = M_global / world_size;
    MKL_INT rem    = M_global % world_size;

    MKL_INT M_local = base_M + (rank < rem ? 1 : 0);
    MKL_INT j_start = rank * base_M + (rank < rem ? rank : rem);

    size_t bytes_per_snp = (N + 3) / 4;
    off_t  byte_offset   = 3 + (off_t)j_start * bytes_per_snp;

    // --- STEP 3: Open .bed and Read Local Buffer ---
    snprintf(path_buf, sizeof(path_buf), "%s.bed", prefix);
    int fd = open(path_buf, O_RDONLY);
    if (fd < 0) return -2;

    // Verify 3-byte magic header
    unsigned char header[3];
    if (pread(fd, header, 3, 0) != 3 ||
        header[0] != 0x6C || header[1] != 0x1B || header[2] != 0x01) {
        close(fd);
        return -3;
    }

    size_t local_bytes = (size_t)M_local * bytes_per_snp;
    unsigned char *raw_buf = (unsigned char *)malloc(local_bytes);
    if (!raw_buf) { close(fd); return -4; }

    // Direct offset read (thread-safe, avoids fseek seek-race)
    if (pread(fd, raw_buf, local_bytes, byte_offset) != (ssize_t)local_bytes) {
        free(raw_buf);
        close(fd);
        return -5;
    }
    close(fd);

    // --- STEP 4: Build Local CSR Matrix (Single-Pass in RAM) ---
    MKL_INT *row_counts = (MKL_INT *)calloc(N, sizeof(MKL_INT));
    MKL_INT total_nnz = 0;

    // Pass 1 (In Memory): Count non-zeros per sample row
    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_ptr = raw_buf + (j * bytes_per_snp);
        for (MKL_INT i = 0; i < N; ++i) {
            uint8_t bits = (snp_ptr[i / 4] >> ((i % 4) * 2)) & 0x03;
            if (bits == 0b10 || bits == 0b11) {
                row_counts[i]++;
                total_nnz++;
            }
        }
    }

    // Allocate output CSR arrays
    MKL_INT *row_ptr  = (MKL_INT *)malloc((N + 1) * sizeof(MKL_INT));
    MKL_INT *col_ind  = (MKL_INT *)malloc(total_nnz * sizeof(MKL_INT));
    double  *values   = (double *)malloc(total_nnz * sizeof(double));
    MKL_INT *curr_pos = (MKL_INT *)malloc(N * sizeof(MKL_INT));

    row_ptr[0] = 0;
    for (MKL_INT i = 0; i < N; ++i) {
        row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        curr_pos[i] = row_ptr[i];
    }
    free(row_counts);

    // Pass 2 (In Memory): Populate local column indices [0 .. M_local - 1]
    for (MKL_INT j = 0; j < M_local; ++j) {
        const unsigned char *snp_ptr = raw_buf + (j * bytes_per_snp);
        for (MKL_INT i = 0; i < N; ++i) {
            uint8_t bits = (snp_ptr[i / 4] >> ((i % 4) * 2)) & 0x03;
            double val = 0.0;
            if (bits == 0b10) val = 1.0;
            else if (bits == 0b11) val = 2.0;

            if (val > 0.0) {
                MKL_INT idx = curr_pos[i]++;
                col_ind[idx] = j; // Local column index [0 .. M_local - 1]
                values[idx]  = val;
            }
        }
    }

    free(raw_buf);
    free(curr_pos);

    *load_time = cpu_timer_destroy(&timer);
    *out_N = N;
    *out_M_glob = M_global;
    *out_M_local = M_local;
    *out_nnz = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values = values;

    return 0;
}

int load_plink_partition_mmap_mpi(
    const char *prefix, const int rank,
    const int world_size, double *load_time,
    MKL_INT *out_N, MKL_INT *out_M_local,
    MKL_INT *out_M_glob, MKL_INT *out_nnz,
    MKL_INT **out_row_ptr, MKL_INT **out_col_ind,
    double **out_values, bool print_time
) {
    CPUTimer timer;
    cpu_timer_init(&timer, "Load data time (mmap)", print_time);

    char path_buf[512];
    MKL_INT N = 0, M_global = 0;

    // --- STEP 1: Parse global N and M on Rank 0 ---
    if (rank == 0) {
        snprintf(path_buf, sizeof(path_buf), "%s/data.fam", prefix);
        N = count_file_lines(path_buf);

        snprintf(path_buf, sizeof(path_buf), "%s/data.bim", prefix);
        M_global = count_file_lines(path_buf);
    }

    MPI_Bcast(&N, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M_global, 1, MPI_MKL_INT, 0, MPI_COMM_WORLD);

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

    // Allocate output CSR arrays
    MKL_INT *row_ptr  = (MKL_INT *)malloc(((size_t)N + 1) * sizeof(MKL_INT));
    MKL_INT *col_ind  = (MKL_INT *)malloc((total_nnz > 0 ? (size_t)total_nnz : 1) * sizeof(MKL_INT));
    double  *values   = (double *)malloc((total_nnz > 0 ? (size_t)total_nnz : 1) * sizeof(double));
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

    // Release mapped pages and scratch array
    munmap(mapped, map_len);
    free(curr_pos);

    *load_time   = cpu_timer_destroy(&timer);
    *out_N       = N;
    *out_M_glob  = M_global;
    *out_M_local = M_local;
    *out_nnz     = total_nnz;
    *out_row_ptr = row_ptr;
    *out_col_ind = col_ind;
    *out_values  = values;

    return 0;
}

int save_dist_mat_bin_mpi(
    const char *file_path, const MKL_INT N,
    const unsigned int seed, const int d,
    const int n_iter, const MKL_INT num_K_nbs,
    const MKL_INT *K_nb, const int rank,
    const int world_size, double *save_time,
    bool print_time
) {
    CPUTimer timer;
    cpu_timer_init(&timer, "Save KNN indices", print_time);

    MKL_INT N_start, N_end;
    get_start_end(N, rank, world_size, &N_start, &N_end);
    MKL_INT N_local = N_end - N_start;
    
    // Header format: N (int32_t), seed (uint32_t), d (int32_t), n_iter (int32_t), num_K_nbs (int32_t)
    size_t header_size = 5 * sizeof(int32_t); // 20 bytes

    // 1. Rank 0 creates/truncates file and writes 32-bit binary header
    if (rank == 0) {
        int fd = open(file_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            perror("Rank 0 failed to create binary output file");
            return 1;
        }

        int32_t N_32          = (int32_t)N;
        uint32_t seed_32      = (uint32_t)seed;
        int32_t d_32          = (int32_t)d;
        int32_t n_iter_32     = (int32_t)n_iter;
        int32_t num_K_nbs_32  = (int32_t)num_K_nbs;

        char header_buf[32];
        char *ptr = header_buf;
        memcpy(ptr, &N_32,         sizeof(int32_t));   ptr += sizeof(int32_t);
        memcpy(ptr, &seed_32,      sizeof(uint32_t));  ptr += sizeof(uint32_t);
        memcpy(ptr, &d_32,         sizeof(int32_t));   ptr += sizeof(int32_t);
        memcpy(ptr, &n_iter_32,    sizeof(int32_t));   ptr += sizeof(int32_t);
        memcpy(ptr, &num_K_nbs_32, sizeof(int32_t));

        if (write(fd, header_buf, header_size) != (ssize_t)header_size) {
            perror("Error writing header");
            close(fd);
            return 1;
        }
        close(fd);
    }

    // Wait until Rank 0 finishes creating the file and writing the header
    MPI_Barrier(MPI_COMM_WORLD);

    // 2. Convert local MKL_INT indices to int32_t buffer for binary output
    size_t total_elements = (size_t)N_local * num_K_nbs;
    int32_t *K_nb_32 = (int32_t *)malloc(total_elements * sizeof(int32_t));
    if (!K_nb_32 && total_elements > 0) {
        fprintf(stderr, "Rank %d failed to allocate int32_t conversion buffer\n", rank);
        return 1;
    }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        K_nb_32[i] = (int32_t)K_nb[i];
    }

    // 3. Open file for parallel writing on all ranks
    int fd = open(file_path, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "Rank %d failed opening file for pwrite\n", rank);
        free(K_nb_32);
        return 1;
    }

    // 4. Compute target file offset and perform offset-based write
    off_t target_offset = (off_t)header_size + ((off_t)N_start * num_K_nbs * sizeof(int32_t));
    size_t total_bytes  = total_elements * sizeof(int32_t);

    size_t bytes_written = 0;
    const char *byte_ptr = (const char *)K_nb_32;

    while (bytes_written < total_bytes) {
        ssize_t ret = pwrite(
            fd, byte_ptr + bytes_written,
            total_bytes - bytes_written,
            target_offset + (off_t)bytes_written
        );

        if (ret <= 0) {
            fprintf(stderr, "Rank %d error writing payload at offset %ld\n", rank, target_offset);
            close(fd);
            free(K_nb_32);
            return 1;
        }
        bytes_written += ret;
    }

    close(fd);
    free(K_nb_32);

    if (rank == 0) {
        printf("Successfully saved distributed K-nearest neighbor indices (int32_t) to %s\n", file_path);
    }

    *save_time = cpu_timer_destroy(&timer);

    return 0;
}
