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

void calculate_split_m(
    const MKL_INT N, const MKL_INT M_local,
    const MKL_INT M_global, const int rank,
    const int world_size, const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, MKL_INT *K_nb,
    double *block_power_time, double *knn_time,
    bool print_result, const unsigned int seed
);
int save_dist_mat_bin_split_m(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    const int rank, const int world_size,
    double *save_time, bool print_time
);