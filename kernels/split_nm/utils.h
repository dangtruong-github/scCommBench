#pragma once

#include <mpi.h>

typedef struct {
    int      P_r;
    int      P_c;
    int      row_id;   // [0 .. P_r - 1]
    int      col_id;   // [0 .. P_c - 1]
    MPI_Comm row_comm; // P_c ranks sharing the same sample rows
    MPI_Comm col_comm; // P_r ranks sharing the same SNP columns
} Grid2D;

void choose_2d_grid_dims(
    const int world_size, const MKL_INT N, const MKL_INT M,
    int *out_Pr, int *out_Pc
);
void init_2d_grid(
    const int rank, const int world_size,
    const MKL_INT N, const MKL_INT M,
    Grid2D *grid
);
void free_2d_grid(Grid2D *grid);
void get_row_range_4aligned(
    const MKL_INT N, const int row_id, const int P_r,
    MKL_INT *N_start, MKL_INT *N_end
);
int pread_2d_tile_to_heap(
    const int fd,
    unsigned char *heap_buf,
    const off_t col_byte_offset,
    const MKL_INT M_local,
    const size_t bytes_per_snp,
    const size_t b_start,
    const size_t slice_bytes
);
void get_contiguous_range(
    const MKL_INT total, const int part_id, const int num_parts,
    MKL_INT *start, MKL_INT *end
);
void orthonormalize_v_2d(
    const MKL_INT M_local, const int d,
    double *V_local, double *Vt_R, MPI_Comm row_comm
);

void block_power_iter_split_nm(
    const MKL_INT N_local, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U_local,
    const int col_id, MPI_Comm row_comm,
    MPI_Comm col_comm, unsigned int random_state
);
void block_power_iter_split_nm_tp(
    const MKL_INT N_local, const MKL_INT M_local, const int d,
    const int n_iter, const MKL_INT *row_ptr,
    const MKL_INT *col_ind, const double *values,
    const char *log_dir, double *U_local,
    const int col_id, MPI_Comm row_comm,
    MPI_Comm col_comm, unsigned int random_state
);

void knn_extract_split_nm(
    const MKL_INT N, const MKL_INT N_start,
    const MKL_INT N_end, const MKL_INT sub_start_off,
    const MKL_INT sub_end_off, const int d,
    const MKL_INT num_K_nbs, const char *log_dir,
    const double *U_local, MKL_INT *K_nbs_sub,
    const Grid2D *grid
);

int save_dist_mat_bin_split_nm(
    const char *file_path, const char *log_dir,
    const MKL_INT N, const MKL_INT global_sub_start,
    const MKL_INT N_sub, const unsigned int seed,
    const int d, const int n_iter,
    const MKL_INT num_K_nbs, const MKL_INT *K_nb_sub,
    const int rank, double *save_time
);
