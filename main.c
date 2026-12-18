#include "main.h"

// Function pointer type matching all runner implementations
typedef int (*RunnerFn)(
    int rank, int world_size, int d, int n_iter, unsigned int seed,
    int num_K_nbs, const char *read_prefix, const char *save_path,
    const char *log_dir, double *load_data_time, double *block_power_time,
    double *knn_time, double *save_time, MKL_INT *N_global,
    MKL_INT *M_global, MKL_INT *nnz
);

typedef struct {
    const char *key;
    const char *label;
    RunnerFn    fn;
} ModeEntry;

// Lookup table: add new modes here
static const ModeEntry MODE_MAP[] = {
    { "split_m",              "split M version",                      run_split_m              },
    { "naive_seq",            "naive sequential version",             run_naive_seq            },
    { "split_n",              "split N version",                      run_split_n              },
    { "split_nm",             "split NM 2D grid version",             run_split_nm             },
    { "split_m_nnz",          "split M by nnz version",               run_split_m_nnz          },
    { "split_m_bc",           "split M interleaved version",          run_split_m_bc           },

    { "naive_seq_dual_csr",   "naive dual csr sequential version",    run_naive_seq_dual_csr   },
    { "split_m_dual_csr",     "split M dual csr version",             run_split_m_dual_csr     },
    { "split_n_dual_csr",     "split N dual csr version",             run_split_n_dual_csr     },
    { "split_nm_dual_csr",    "split NM 2D grid dual csr version",    run_split_nm_dual_csr    },
    { "split_m_nnz_dual_csr", "split M by nnz dual csr version",      run_split_m_nnz_dual_csr },
    { "split_m_bc_dual_csr",  "split M interleaved dual csr version", run_split_m_bc_dual_csr  },

    { "split_m_tp",   "split M transposed version",    run_split_m_tp   },  
    { "naive_seq_tp",   "naive transposed sequential version",    run_naive_seq_tp   }, 
    { "split_n_tp",              "split N transposed version",                      run_split_n_tp              }, 
    { "split_nm_tp",             "split NM 2D grid transposed version",             run_split_nm_tp },
    { "split_m_nnz_tp",   "split M by nnz transposed version",    run_split_m_nnz_tp   },  
    { "split_m_bc_tp",   "split M interleaved transposed version",    run_split_m_bc_tp   },  
};

static const size_t NUM_MODES = sizeof(MODE_MAP) / sizeof(MODE_MAP[0]);

void print_usage(const char *prog_name) {
    printf("Usage: %s [options]\n", prog_name);
    printf("Options:\n");
    printf("  -m, --mode <str>      Execution mode: ");
    for (size_t i = 0; i < NUM_MODES; ++i) {
        printf("\"%s\"%s", MODE_MAP[i].key, (i + 1 < NUM_MODES) ? ", " : "");
    }
    printf(" (default: \"%s\")\n", MODE_MAP[0].key);
    printf("  -d <int>              Dimensions / z_pcs (default: 5)\n");
    printf("  -n, --n-iter <int>    Number of iterations (default: 1000)\n");
    printf("  -k, --num-k-nbs <int> Number of K nearest neighbors (default: 100)\n");
    printf("  -s, --seed <int>      Random seed (default: 42)\n");
    printf("  -r, --read <str>      Read prefix path (default: \"data/hgdp.qc.pruned\")\n");
    printf("  -o, --save <str>      Save path (default: \"data/hgdp.qc.pruned.bin\")\n");
    printf("  -l, --log-dir <str>   Log directory path (default: \"logs\")\n");
    printf("  -h, --help            Display this help menu\n");
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    MPI_Win win;
    void *baseptr;
    MPI_Win_allocate(0, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &baseptr, &win);

    // Default hyperparameters
    const char *mode = MODE_MAP[0].key;
    int d = 5;
    int n_iter = 1000;
    int num_K_nbs = 100;
    unsigned int seed = 42;
    const char *read_prefix = "data/hgdp.qc.pruned";
    const char *save_path = "data/hgdp.qc.pruned.bin";
    const char *log_dir = "logs";

    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--mode") == 0) && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            d = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--n-iter") == 0) && i + 1 < argc) {
            n_iter = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-k") == 0 || strcmp(argv[i], "--num-k-nbs") == 0) && i + 1 < argc) {
            num_K_nbs = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) && i + 1 < argc) {
            seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-r") == 0 || strcmp(argv[i], "--read") == 0) && i + 1 < argc) {
            read_prefix = argv[++i];
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--save") == 0) && i + 1 < argc) {
            save_path = argv[++i];
        } else if ((strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--log-dir") == 0) && i + 1 < argc) {
            log_dir = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            if (rank == 0) print_usage(argv[0]);
            MPI_Win_free(&win);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
                print_usage(argv[0]);
            }
            MPI_Win_free(&win);
            MPI_Finalize();
            return 1;
        }
    }

    // Look up mode in MODE_MAP
    const ModeEntry *selected = NULL;
    for (size_t i = 0; i < NUM_MODES; ++i) {
        if (strcmp(mode, MODE_MAP[i].key) == 0) {
            selected = &MODE_MAP[i];
            break;
        }
    }

    if (!selected) {
        if (rank == 0) {
            fprintf(stderr, "Invalid mode: \"%s\"\n", mode);
            print_usage(argv[0]);
        }
        MPI_Win_free(&win);
        MPI_Finalize();
        return 1;
    }

    // Configuration summary
    if (rank == 0) {
        printf("Configuration loaded:\n");
        printf("  mode        : %s\n", selected->key);
        printf("  d           : %d\n", d);
        printf("  n_iter      : %d\n", n_iter);
        printf("  num_K_nbs   : %d\n", num_K_nbs);
        printf("  seed        : %u\n", seed);
        printf("  read_prefix : %s\n", read_prefix);
        printf("  save_path   : %s\n", save_path);
        printf("  log_dir     : %s\n\n", log_dir);
        printf("Running %s...\n", selected->label);
    }

    double load_data_time, block_power_time, knn_time, save_time;
    double total_exec_time;

    MKL_INT N_global, M_global, nnz;

    int run_status = selected->fn(
        rank, world_size, d, n_iter, seed,
        num_K_nbs, read_prefix, save_path,
        log_dir, &load_data_time, &block_power_time,
        &knn_time, &save_time, &N_global, &M_global, &nnz
    );

    if (run_status) {
        MPI_Win_free(&win);
        MPI_Finalize();
        return run_status;
    }

    total_exec_time = load_data_time + block_power_time + knn_time + save_time;

    MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, 0, win);
    {
        printf("Timing of rank %d\n", rank);
        printf("Load data time %.4f seconds\n", load_data_time);
        printf("Block power iter computation time: %.4f seconds\n", block_power_time);
        printf("KNN indices computation time: %.4f seconds\n", knn_time);
        printf("Total computation time: %.4f seconds\n", block_power_time + knn_time);
        printf("Save data time: %.4f seconds\n", save_time);
        printf("Total execution time: %.4f seconds\n", total_exec_time);
        printf("-------------------\n");
    }
    MPI_Win_unlock(0, win);

    MPI_Allreduce(MPI_IN_PLACE, &total_exec_time, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_flops = get_theoretical_flop(N_global, M_global, d, n_iter, nnz);
        printf("Total Application FLOPs : %.3e (%.2f GFLOP/s)\n",
               total_flops, (total_flops / total_exec_time) / 1e9
        );
        printf("Maximum Execution Time: %.4f seconds\n", total_exec_time);
    }

    MPI_Win_free(&win);
    MPI_Finalize();
    return 0;
}
