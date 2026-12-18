#pragma once

#include <string.h>
#include <stddef.h>
#include <omp.h>

#include <fcntl.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../utils.h"

typedef struct {
    double dist_sq;
    MKL_INT index;
} DistPair;

int run_naive_seq(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_n(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_nm(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_nnz(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_bc(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_naive_seq_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_n_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_nm_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_nnz_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_bc_dual_csr(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_naive_seq_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_nnz_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_n_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_nm_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);
int run_split_m_bc_tp(
    const int rank, const int world_size, const int d,
    const int n_iter, const unsigned int seed,
    const MKL_INT num_K_nbs, const char *read_prefix,
    const char *save_path, const char *log_dir,
    double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time,
    MKL_INT *N_glob_out, MKL_INT *M_glob_out, MKL_INT *nnz_out
);

// Standard binary max-heap sift-down
static inline void heapify_down(DistPair *heap, MKL_INT size, MKL_INT idx) {
    while (1) {
        MKL_INT largest = idx;
        MKL_INT left = 2 * idx + 1;
        MKL_INT right = 2 * idx + 2;

        if (left < size && heap[left].dist_sq > heap[largest].dist_sq) {
            largest = left;
        }
        if (right < size && heap[right].dist_sq > heap[largest].dist_sq) {
            largest = right;
        }
        if (largest == idx) break;

        DistPair tmp = heap[idx];
        heap[idx] = heap[largest];
        heap[largest] = tmp;

        idx = largest;
    }
}

// Standard binary max-heap sift-up
static inline void heapify_up(DistPair *heap, MKL_INT idx) {
    while (idx > 0) {
        MKL_INT parent = (idx - 1) / 2;
        if (heap[idx].dist_sq > heap[parent].dist_sq) {
            DistPair tmp = heap[idx];
            heap[idx] = heap[parent];
            heap[parent] = tmp;
            idx = parent;
        } else {
            break;
        }
    }
}

// Helper to count lines in a text file (.fam / .bim / .bin)
static inline MKL_INT count_file_lines(const char *path) {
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

/**
 * Page-aligns an arbitrary pointer (such as an offset-adjusted mmap slice)
 * and issues a portable POSIX page-cache hint without mutating memory.
 */
static inline void advise_mmap_range(const void *ptr, size_t bytes, int advice) {
    if (!ptr || bytes == 0) return;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;

    uintptr_t addr         = (uintptr_t)ptr;
    uintptr_t aligned_addr = addr & ~((uintptr_t)page_size - 1);
    size_t    aligned_len  = bytes + (size_t)(addr - aligned_addr);

    posix_madvise((void *)aligned_addr, aligned_len, advice);
}

/**
 * Queries currently available physical RAM on the local CPU node.
 */
static inline size_t get_available_ram_bytes(void) {
    long avail_pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size   = sysconf(_SC_PAGESIZE);
    if (avail_pages > 0 && page_size > 0) {
        return (size_t)avail_pages * (size_t)page_size;
    }
    return 4ULL * 1024 * 1024 * 1024; // Conservative 4 GB fallback
}

static inline int64_t lower_bound_mkl(
    const MKL_INT *arr, int64_t lo, int64_t hi, MKL_INT target
) {
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

void read_proc_mem_kb(long *rss_kb, long *hwm_kb);
void mem_tracker_log(int rank, const char *folder, const char *stage);
void mem_tracker_log_iter(int rank, const char *folder, const char *prefix, int iter);
void mem_tracker_finish(int rank, const char *folder, int world_size);
void time_tracker_init(int rank, const char *log_dir);
void time_tracker_log(int rank, const char *log_dir, const char *stage, double elapsed_sec);
void time_tracker_log_iter(int rank, const char *log_dir, const char *stage, int iter, double elapsed_sec);
void time_tracker_finish(int rank, const char *log_dir, int world_size);
int get_local_node_ranks(void);

typedef struct {
    MKL_INT  rows;
    MKL_INT  cols;
    MKL_INT  nnz;
    MKL_INT *row_ptr;       /* length rows + 1 */
    MKL_INT *col_ind;       /* length max(nnz, 1) */
    double  *values;        /* length max(nnz, 1) */
    int      is_mmap;       /* 0 = heap (free), 1 = disk-backed mmap (munmap) */
    size_t   row_ptr_bytes;
    size_t   col_ind_bytes;
    size_t   values_bytes;
} LocalCsrMatrix;

void local_csr_free(LocalCsrMatrix *mat);
const char *get_scratch_dir(void);
int write_all_bytes(int fd, const void *buf, size_t total_bytes);
int open_unlinked_scratch_fd(const int rank, const char *tag, const char *prefix);

MKL_INT count_bed_row_nnz(
    const unsigned char *snp_slice,
    const MKL_INT full_bytes,
    const int has_tail,
    const uint8_t tail_mask
);
void decode_bed_row(
    const unsigned char *snp_ptr,
    const MKL_INT full_bytes,
    const int has_tail,
    const MKL_INT tail_base,
    const MKL_INT N,
    MKL_INT *col_ind,
    double *values,
    MKL_INT idx
);
