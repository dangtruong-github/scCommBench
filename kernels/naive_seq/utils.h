#pragma once

#include "../kernels.h"

int build_xt_from_bed(
    const unsigned char *raw_buf, void *mapped_base, const size_t map_len,
    const MKL_INT N, const MKL_INT M, const int64_t total_nnz_64,
    const bool use_heap_xt, const char *log_dir,
    LocalCsrMatrix *out_xt, const char *prefix_fd
);
