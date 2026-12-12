import argparse
import os
import struct
import time
import numpy as np
from numba import njit, prange
from sklearn.utils.extmath import svd_flip


def _build_byte_lut() -> np.ndarray:
    """
    Precomputes a (256, 4) float64 lookup table for all possible PLINK BED byte values.
    2-bit encoding: 00 -> 0.0, 01 -> 0.0 (missing), 10 -> 1.0, 11 -> 2.0
    """
    g_map = np.array([0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    lut = np.empty((256, 4), dtype=np.float64)
    for byte_val in range(256):
        lut[byte_val, 0] = g_map[byte_val & 3]
        lut[byte_val, 1] = g_map[(byte_val >> 2) & 3]
        lut[byte_val, 2] = g_map[(byte_val >> 4) & 3]
        lut[byte_val, 3] = g_map[(byte_val >> 6) & 3]
    return lut


@njit(parallel=True, fastmath=True)
def _matvec_bed_forward_chunk(
    bed_chunk: np.ndarray,
    V_chunk: np.ndarray,
    U: np.ndarray,
    lut: np.ndarray,
    N: int,
    accumulate: bool,
):
    """
    Computes U += X_chunk @ V_chunk (or U = X_chunk @ V_chunk if accumulate=False).
    Parallelized across sample blocks so threads never collide on writes to U.
    """
    M_chunk, _ = bed_chunk.shape
    z = V_chunk.shape[1]
    n_blocks = (N + 3) // 4

    for b in prange(n_blocks):
        base = b * 4
        rem = N - base
        if rem > 4:
            rem = 4

        acc = np.zeros((4, z), dtype=np.float64)

        for m in range(M_chunk):
            byte_val = bed_chunk[m, b]
            if byte_val == 0:
                continue  # All 4 genotypes are 0.0 -> skip immediately

            g0 = lut[byte_val, 0]
            g1 = lut[byte_val, 1]
            g2 = lut[byte_val, 2]
            g3 = lut[byte_val, 3]

            for k in range(z):
                v_mk = V_chunk[m, k]
                acc[0, k] += g0 * v_mk
                acc[1, k] += g1 * v_mk
                acc[2, k] += g2 * v_mk
                acc[3, k] += g3 * v_mk

        if accumulate:
            for r in range(rem):
                for k in range(z):
                    U[base + r, k] += acc[r, k]
        else:
            for r in range(rem):
                for k in range(z):
                    U[base + r, k] = acc[r, k]


@njit(parallel=True, fastmath=True)
def _matvec_bed_transpose_chunk(
    bed_chunk: np.ndarray,
    U: np.ndarray,
    W_chunk: np.ndarray,
    lut: np.ndarray,
    N: int,
):
    """
    Computes W_chunk = X_chunk.T @ U for a slice of SNPs.
    Parallelized across SNPs m in prange(M_chunk).
    """
    M_chunk, _ = bed_chunk.shape
    z = U.shape[1]
    full_bytes = N // 4
    rem = N % 4

    for m in prange(M_chunk):
        acc = np.zeros(z, dtype=np.float64)

        for b in range(full_bytes):
            byte_val = bed_chunk[m, b]
            if byte_val == 0:
                continue

            base = b * 4
            g0 = lut[byte_val, 0]
            g1 = lut[byte_val, 1]
            g2 = lut[byte_val, 2]
            g3 = lut[byte_val, 3]

            for k in range(z):
                acc[k] += (
                    g0 * U[base, k]
                    + g1 * U[base + 1, k]
                    + g2 * U[base + 2, k]
                    + g3 * U[base + 3, k]
                )

        if rem > 0:
            byte_val = bed_chunk[m, full_bytes]
            if byte_val != 0:
                base = full_bytes * 4
                for r in range(rem):
                    g = lut[byte_val, r]
                    if g != 0.0:
                        for k in range(z):
                            acc[k] += g * U[base + r, k]

        for k in range(z):
            W_chunk[m, k] = acc[k]


def open_plink_bed_hybrid(prefix: str, max_ram_gb: float = 0.0, N_limit: int = None):
    """
    Loads up to `max_ram_gb` of the PLINK BED matrix directly into RAM,
    and keeps any overflow on disk via zero-copy memory-mapping.
    """
    fam_path = f"{prefix}/data.fam"
    bim_path = f"{prefix}/data.bim"
    bed_path = f"{prefix}/data.bed"

    with open(fam_path, "r") as f:
        N_total = sum(1 for _ in f)
    with open(bim_path, "r") as f:
        M = sum(1 for _ in f)

    bytes_per_snp = (N_total + 3) // 4

    with open(bed_path, "rb") as f:
        magic = f.read(3)
        if len(magic) < 3 or magic[:2] != b"\x6c\x1b":
            raise ValueError(f"File '{bed_path}' is not a valid PLINK BED file.")
        if magic[2] != 1:
            raise ValueError("Only SNP-major mode (0x01) PLINK files are supported.")

    file_bytes = os.path.getsize(bed_path) - 3
    expected_bytes = M * bytes_per_snp
    if file_bytes != expected_bytes:
        raise ValueError(
            f"BED byte count mismatch: expected {expected_bytes} bytes for "
            f"N={N_total}, M={M}, but read {file_bytes} bytes."
        )

    N = min(N_limit, N_total) if (N_limit is not None and N_limit < N_total) else N_total

    # Calculate how many SNP rows fit within the RAM cap
    max_ram_bytes = max(0, int(max_ram_gb * (1024**3)))
    M_ram = min(M, max_ram_bytes // bytes_per_snp) if bytes_per_snp > 0 else 0
    M_disk = M - M_ram

    ram_chunk = None
    disk_mmap = None

    if M_ram > 0:
        with open(bed_path, "rb") as f:
            f.seek(3)
            raw_ram = np.fromfile(f, dtype=np.uint8, count=M_ram * bytes_per_snp)
            ram_chunk = raw_ram.reshape((M_ram, bytes_per_snp))

    if M_disk > 0:
        disk_offset = 3 + (M_ram * bytes_per_snp)
        disk_mmap = np.memmap(
            bed_path,
            dtype=np.uint8,
            mode="r",
            offset=disk_offset,
            shape=(M_disk, bytes_per_snp),
        )

    return ram_chunk, disk_mmap, N, M


def _forward_pass(ram_chunk, disk_mmap, V, U, lut, N):
    """Dispatches forward matrix multiplication across RAM and disk chunks."""
    M_ram = ram_chunk.shape[0] if ram_chunk is not None else 0

    if ram_chunk is not None:
        _matvec_bed_forward_chunk(ram_chunk, V[:M_ram], U, lut, N, accumulate=False)

    if disk_mmap is not None:
        _matvec_bed_forward_chunk(
            disk_mmap, V[M_ram:], U, lut, N, accumulate=(M_ram > 0)
        )


def _transpose_pass(ram_chunk, disk_mmap, U, W, lut, N):
    """Dispatches transpose matrix multiplication across RAM and disk chunks."""
    M_ram = ram_chunk.shape[0] if ram_chunk is not None else 0

    if ram_chunk is not None:
        _matvec_bed_transpose_chunk(ram_chunk, U, W[:M_ram], lut, N)

    if disk_mmap is not None:
        _matvec_bed_transpose_chunk(disk_mmap, U, W[M_ram:], lut, N)


def block_power_iteration(
    ram_chunk: np.ndarray,
    disk_mmap: np.ndarray,
    N: int,
    M: int,
    z: int,
    n_iter: int = 20,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """Hybrid RAM/Disk Block Power Iteration on packed 2-bit BED data."""
    t_init_start = time.perf_counter()
    rng = np.random.RandomState(random_state)
    lut = _build_byte_lut()

    V_init = rng.randn(M, z)
    V, _ = np.linalg.qr(V_init)

    U = np.empty((N, z), dtype=np.float64)
    W = np.empty((M, z), dtype=np.float64)
    t_init = time.perf_counter() - t_init_start

    # Warmup / Iteration 0 includes Numba JIT compilation overhead
    t_iter0_start = time.perf_counter()
    if n_iter > 0:
        _forward_pass(ram_chunk, disk_mmap, V, U, lut, N)
        _transpose_pass(ram_chunk, disk_mmap, U, W, lut, N)
        V, _ = np.linalg.qr(W)
    t_iter0 = (time.perf_counter() - t_iter0_start) if n_iter > 0 else 0.0

    # Remaining steady-state iterations
    t_loop_start = time.perf_counter()
    for _ in range(max(0, n_iter - 1)):
        _forward_pass(ram_chunk, disk_mmap, V, U, lut, N)
        _transpose_pass(ram_chunk, disk_mmap, U, W, lut, N)
        V, _ = np.linalg.qr(W)
    t_loop = time.perf_counter() - t_loop_start

    t_svd_start = time.perf_counter()
    Z = np.empty((N, z), dtype=np.float64)
    _forward_pass(ram_chunk, disk_mmap, V, Z, lut, N)

    U_tilde, S, V_R_t = np.linalg.svd(Z, full_matrices=False)

    U_final = U_tilde
    V_final = V @ V_R_t.T
    Vh_final = V_final.T

    U_final, Vh_final = svd_flip(U_final, Vh_final)
    Z_final = U_final * S
    t_svd = time.perf_counter() - t_svd_start

    timings = {
        "bpi_init": t_init,
        "bpi_iter0_jit": t_iter0,
        "bpi_steady_loop": t_loop,
        "bpi_steady_iters": max(0, n_iter - 1),
        "bpi_final_svd": t_svd,
    }
    return Z_final, timings


def extract_knn_indices(Z_data: np.ndarray, num_K_nbs: int, batch_size: int = 2048) -> np.ndarray:
    """
    Computes K-nearest neighbor indices matrix (N x num_K_nbs) in row batches
    to avoid allocating an N x N distance matrix in RAM.
    """
    N = Z_data.shape[0]
    actual_k = min(num_K_nbs, N)
    sq_norms = np.sum(Z_data**2, axis=1)

    K_nbs = np.empty((N, actual_k), dtype=np.int32)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        Z_batch = Z_data[start:end]
        batch_len = end - start

        D_sq = np.maximum(
            0.0,
            sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * (Z_batch @ Z_data.T),
        )
        top_k_partition = np.argpartition(D_sq, actual_k - 1, axis=1)[:, :actual_k]

        row_indices = np.arange(batch_len)[:, None]
        partition_dists = D_sq[row_indices, top_k_partition]
        sorted_order = np.argsort(partition_dists, axis=1)

        K_nbs[start:end] = top_k_partition[row_indices, sorted_order]

    if num_K_nbs > actual_k:
        padding = np.full((N, num_K_nbs - actual_k), -1, dtype=np.int32)
        K_nbs = np.hstack([K_nbs, padding])

    return K_nbs


def save_knn_bin(file_path: str, N: int, seed: int, d: int, n_iter: int, num_K_nbs: int, K_nbs: np.ndarray):
    header = struct.pack("iIiii", N, seed, d, n_iter, num_K_nbs)
    with open(file_path, "wb") as f:
        f.write(header)
        K_nbs.astype(np.int32).tofile(f)


def _fmt_duration(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 60.0:
        return f"{seconds:.3f} s"
    mins, secs = divmod(seconds, 60.0)
    return f"{int(mins)}m {secs:.2f}s"


def generate_and_save_knn_matrix(
    prefix: str,
    output_path: str,
    d: int,
    n_iter: int,
    seed: int,
    num_K_nbs: int,
    max_ram_gb: float = 0.0,
    N_override: int = None,
):
    t_total_start = time.perf_counter()

    print("=== 1. Opening Hybrid RAM/Disk PLINK BED File ===")
    t0 = time.perf_counter()
    ram_chunk, disk_mmap, N, M = open_plink_bed_hybrid(
        prefix, max_ram_gb=max_ram_gb, N_limit=N_override
    )
    t_load = time.perf_counter() - t0

    ram_gb_used = (ram_chunk.nbytes / (1024**3)) if ram_chunk is not None else 0.0
    disk_gb_mapped = (disk_mmap.nbytes / (1024**3)) if disk_mmap is not None else 0.0
    total_gb = ram_gb_used + disk_gb_mapped
    ram_pct = (ram_gb_used / total_gb * 100.0) if total_gb > 0 else 0.0
    read_bw = (ram_gb_used / t_load) if (t_load > 0 and ram_gb_used > 0) else 0.0

    print(f"  Prefix      : {prefix}")
    print(f"  Shape (N,M) : ({N}, {M})")
    print(f"  Total Size  : {total_gb:.2f} GB (Cap: {max_ram_gb:.2f} GB)")
    print(f"  In RAM      : {ram_gb_used:.2f} GB ({ram_pct:.1f}%)")
    print(f"  Disk Mmap   : {disk_gb_mapped:.2f} GB ({100.0 - ram_pct:.1f}%)")
    print(f"  Load Time   : {_fmt_duration(t_load)}" + (f" ({read_bw:.2f} GB/s)" if read_bw > 0 else "") + "\n")

    print("=== 2. Running Block Power Iteration & Extracting K-Nearest Neighbors ===")
    print(f"  Parameters  : d={d}, n_iter={n_iter}, seed={seed}, K={num_K_nbs}")
    t0 = time.perf_counter()
    Z_py, bpi_timings = block_power_iteration(
        ram_chunk, disk_mmap, N=N, M=M, z=d, n_iter=n_iter, random_state=seed
    )
    t_bpi = time.perf_counter() - t0

    t0 = time.perf_counter()
    K_nbs_py = extract_knn_indices(Z_py, num_K_nbs=num_K_nbs)
    t_knn = time.perf_counter() - t0

    print("\n=== 3. Saving Binary Output Matrix ===")
    t0 = time.perf_counter()
    save_knn_bin(output_path, N=N, seed=seed, d=d, n_iter=n_iter, num_K_nbs=num_K_nbs, K_nbs=K_nbs_py)
    t_save = time.perf_counter() - t0
    print(f"  Successfully saved binary K-nearest neighbor indices (int32) to: {output_path}")

    t_total = time.perf_counter() - t_total_start
    steady_iters = bpi_timings["bpi_steady_iters"]
    avg_iter_ms = (
        (bpi_timings["bpi_steady_loop"] / steady_iters) * 1000.0
        if steady_iters > 0
        else 0.0
    )
    effective_gb_per_iter = total_gb * 2.0  # Forward + Transpose pass
    iter_bw = (
        (effective_gb_per_iter * steady_iters / bpi_timings["bpi_steady_loop"])
        if (steady_iters > 0 and bpi_timings["bpi_steady_loop"] > 0)
        else 0.0
    )

    print("\n=== 4. Execution Time Breakdown ===")
    print(f"  1. Data Load (RAM + Mmap) : {_fmt_duration(t_load):>10} ({t_load / t_total * 100:5.1f}%)")
    print(f"  2. Block Power Iteration  : {_fmt_duration(t_bpi):>10} ({t_bpi / t_total * 100:5.1f}%)")
    print(f"     - QR Init & LUT        : {_fmt_duration(bpi_timings['bpi_init']):>10}")
    print(f"     - Iter 1 (incl. JIT)   : {_fmt_duration(bpi_timings['bpi_iter0_jit']):>10}")
    print(f"     - Steady Loop ({steady_iters} it) : {_fmt_duration(bpi_timings['bpi_steady_loop']):>10} ({avg_iter_ms:.2f} ms/iter, {iter_bw:.2f} GB/s)")
    print(f"     - Final Projection/SVD : {_fmt_duration(bpi_timings['bpi_final_svd']):>10}")
    print(f"  3. KNN Extraction         : {_fmt_duration(t_knn):>10} ({t_knn / t_total * 100:5.1f}%)")
    print(f"  4. Save Binary Output     : {_fmt_duration(t_save):>10} ({t_save / t_total * 100:5.1f}%)")
    print("  ------------------------------------------------")
    print(f"  Total Wall Time           : {_fmt_duration(t_total):>10}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and save binary KNN index matrix from PLINK files.")
    parser.add_argument("-r", "--read", type=str, default="data/hgdp.qc.pruned", help="PLINK prefix (reads .bed, .bim, .fam)")
    parser.add_argument("-o", "--save", type=str, default="data/knn_out.bin", help="Output path for binary KNN index matrix")
    parser.add_argument("-d", "--dim", type=int, default=5, help="Embedding dimension d")
    parser.add_argument("-n", "--n-iters", type=int, default=1000, help="Number of power iterations")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
    parser.add_argument("-k", "--k-neighbors", type=int, default=100, help="Number of nearest neighbors (K) to extract")
    parser.add_argument("-N", "--num-samples", type=int, default=None, help="Optional sample limit N")
    parser.add_argument("-m", "--ram-gb", type=float, default=4.0, help="Max RAM in GB to cache BED matrix (0 = pure disk mmap)")

    args = parser.parse_args()
    generate_and_save_knn_matrix(
        prefix=args.read,
        output_path=args.save,
        d=args.dim,
        n_iter=args.n_iters,
        seed=args.seed,
        num_K_nbs=args.k_neighbors,
        max_ram_gb=args.ram_gb,
        N_override=args.num_samples,
    )
