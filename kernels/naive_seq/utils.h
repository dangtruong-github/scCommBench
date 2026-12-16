#pragma once

void calculate_naive_seq(
    const MKL_INT N, const MKL_INT M, const int d,
    const int n_iter, const MKL_INT num_K_nbs,
    const MKL_INT *row_ptr, const MKL_INT *col_ind,
    const double *values, const char *log_dir,
    MKL_INT *K_nb, double *block_power_time,
    double *knn_time, const unsigned int seed
);

int save_dist_mat_bin_naive_seq(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    double *save_time
);
