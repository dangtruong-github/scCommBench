#pragma once

void get_start_end_4aligned(
    const MKL_INT N, const int rank, const int world_size,
    MKL_INT *N_start, MKL_INT *N_end
);
void orthonormalize_local_v(
    const MKL_INT M, const int d,
    double *V, double *Vt_R
);

void calculate_split_n(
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
void calculate_split_n_tp(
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

int save_dist_mat_bin_split_n(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb,
    const int rank, double *save_time
);
void knn_extract_split_n(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const int d,
    const MKL_INT num_K_nbs, const char *log_dir,
    const double *U_local, MKL_INT *K_nbs
);
