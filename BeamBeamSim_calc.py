import numpy as np
import torch
import PyNAFF
import glob
import os

############################################################################################
########################################## FMA ############################################
############################################################################################

def naff_tune(signal):
    """
    Extract the primary NAFF tune from one 1D turn-by-turn signal.
    """
    signal = np.asarray(signal)

    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional")

    if not np.all(np.isfinite(signal)):
        return np.nan

    signal = signal - np.mean(signal)

    if np.std(signal) == 0:
        return np.nan

    result = PyNAFF.naff(
        signal,
        turns=len(signal) - 1,
        nterms=1,
        window=1,
    )

    if result is None or len(result) == 0:
        return np.nan

    q = float(result[0, 1])

    # Put real-signal conjugate frequencies into [0, 0.5].
    q = abs(q) % 1.0
    q = min(q, 1.0 - q)

    return q

def compute_fma_sliding_chunk(
    model,
    M,
    Data,
    start_traj,
    stop_traj,
    N_turns,
    Nw,
    iterations,
    skip,
    dtype,
    device,
    return_window_tunes=False,
):
    """
    Roll out and calculate sliding-window FMA for one particle chunk.

    Parameters
    ----------
    Data : ndarray, shape (6, N_particles)
        Initial conditions in canonical model ordering:
        [px, py, dp, x, y, z].

    N_turns : int
        Number of stored rollout states.

    Nw : int
        Number of samples in each NAFF window.

    iterations : int
        Number of shifted NAFF windows.

    skip : int
        Number of turns between consecutive window starts.

    Returns
    -------
    FMA_chunk : ndarray, shape (B, 5)
        Columns:
            0: mean Qx
            1: mean Qy
            2: std Qx
            3: std Qy
            4: log10(hypot(std Qx, std Qy))

    Qx_windows, Qy_windows : optional
        Arrays with shape (iterations, B).
    """
    N_var, N_part = Data.shape

    if N_var != 6:
        raise ValueError(
            f"Expected Data shape (6, N_particles), got {Data.shape}"
        )

    if not (0 <= start_traj < stop_traj <= N_part):
        raise ValueError("Invalid start_traj or stop_traj.")

    required_turns = Nw + (iterations - 1) * skip

    if N_turns < required_turns:
        raise ValueError(
            f"N_turns={N_turns} is too small. "
            f"Need at least {required_turns} turns for "
            f"Nw={Nw}, iterations={iterations}, skip={skip}."
        )

    B = stop_traj - start_traj

    print(
        f"chunk {start_traj}:{stop_traj}, "
        f"particles={B}",
        flush=True,
    )

    M_torch = torch.as_tensor(
        M,
        dtype=dtype,
        device=device,
    )

    zt = torch.as_tensor(
        Data[:, start_traj:stop_traj].T,
        dtype=dtype,
        device=device,
    )

    # Only these turns are used by the sliding windows.
    turns_to_store = required_turns

    x_track = np.empty((turns_to_store, B), dtype=np.float64)
    y_track = np.empty((turns_to_store, B), dtype=np.float64)

    previous_training_state = model.training
    model.eval()

    with torch.no_grad():
        for turn in range(N_turns):

            if turn < turns_to_store:
                x_track[turn] = (
                    zt[:, 3]
                    .detach()
                    .cpu()
                    .numpy()
                )

                y_track[turn] = (
                    zt[:, 4]
                    .detach()
                    .cpu()
                    .numpy()
                )

            if turn < N_turns - 1:
                # for i in range(2):
                z_linear = zt @ M_torch.T
                zt = model(z_linear)

    # Restore previous model mode.
    model.train(previous_training_state)

    Qx_windows = np.full(
        (iterations, B),
        np.nan,
        dtype=np.float64,
    )

    Qy_windows = np.full(
        (iterations, B),
        np.nan,
        dtype=np.float64,
    )

    for i in range(iterations):
        window_start = i * skip
        window_stop = window_start + Nw

        for j in range(B):
            Qx_windows[i, j] = naff_tune(
                x_track[window_start:window_stop, j]
            )

            Qy_windows[i, j] = naff_tune(
                y_track[window_start:window_stop, j]
            )

    Qx_mean = np.nanmean(Qx_windows, axis=0)
    Qy_mean = np.nanmean(Qy_windows, axis=0)

    Qx_std = np.nanstd(Qx_windows, axis=0, ddof=0)
    Qy_std = np.nanstd(Qy_windows, axis=0, ddof=0)

    diffusion_rms = np.hypot(Qx_std, Qy_std)

    diffusion_index = np.full(B, np.nan)

    positive = diffusion_rms > 0
    diffusion_index[positive] = np.log10(
        diffusion_rms[positive]
    )

    diffusion_index[diffusion_rms == 0] = -np.inf

    FMA_chunk = np.column_stack([
        Qx_mean,
        Qy_mean,
        Qx_std,
        Qy_std,
        diffusion_index,
    ])

    del zt, x_track, y_track

    if device.type == "cuda":
        torch.cuda.empty_cache()

    if return_window_tunes:
        return FMA_chunk, Qx_windows, Qy_windows

    return FMA_chunk

def compute_fma_sliding_chunked(
    model,
    M,
    Data,
    N_turns,
    Nw,
    iterations,
    skip,
    dtype,
    device,
    chunk_size=1000,
):
    """
    Compute sliding-window FMA for all particles in chunks.
    """
    N_var, N_part = Data.shape

    FMA = np.full(
        (N_part, 5),
        np.nan,
        dtype=np.float64,
    )

    for start_traj in range(0, N_part, chunk_size):
        stop_traj = min(
            start_traj + chunk_size,
            N_part,
        )

        FMA[start_traj:stop_traj] = (
            compute_fma_sliding_chunk(
                model=model,
                M=M,
                Data=Data,
                start_traj=start_traj,
                stop_traj=stop_traj,
                N_turns=N_turns,
                Nw=Nw,
                iterations=iterations,
                skip=skip,
                dtype=dtype,
                device=device,
            )
        )

    return FMA

import warnings

def compute_fma_sim_chunk(
    coords,
    start_traj,
    stop_traj,
    Nw,
    iterations,
    skip,
    x_idx=0,
    y_idx=2,
):
    """
    Sliding-window FMA from existing HDF5 tracking data.

    coords : h5py.Dataset, shape (6, N_particles, N_turns)
        Assumed ordering: [x, px, y, py, z, dp].

    Returns
    -------
    FMA_chunk : ndarray, shape (B, 5)
        [Qx_mean, Qy_mean, Qx_std, Qy_std, diffusion_index]
    """
    required_turns = Nw + (iterations - 1) * skip

    if required_turns > coords.shape[2]:
        raise ValueError(
            f"Need {required_turns} turns, "
            f"but file has {coords.shape[2]}."
        )

    B = stop_traj - start_traj

    print(
        f"Processing particles {start_traj}:{stop_traj}, B={B}",
        flush=True,
    )

    # Read only x and y, and only the turns needed for FMA.
    # Shape: (B, required_turns)
    x_track = np.asarray(
        coords[x_idx, start_traj:stop_traj, :required_turns],
        dtype=np.float64,
    )

    y_track = np.asarray(
        coords[y_idx, start_traj:stop_traj, :required_turns],
        dtype=np.float64,
    )

    Qx_windows = np.full((iterations, B), np.nan)
    Qy_windows = np.full((iterations, B), np.nan)

    for i in range(iterations):
        window_start = i * skip
        window_stop = window_start + Nw

        for j in range(B):
            Qx_windows[i, j] = naff_tune(
                x_track[j, window_start:window_stop]
            )

            Qy_windows[i, j] = naff_tune(
                y_track[j, window_start:window_stop]
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        Qx_mean = np.nanmean(Qx_windows, axis=0)
        Qy_mean = np.nanmean(Qy_windows, axis=0)

        Qx_std = np.nanstd(Qx_windows, axis=0, ddof=0)
        Qy_std = np.nanstd(Qy_windows, axis=0, ddof=0)

    diffusion_rms = np.hypot(Qx_std, Qy_std)

    with np.errstate(divide="ignore", invalid="ignore"):
        diffusion_index = np.log10(diffusion_rms)

    FMA_chunk = np.column_stack([
        Qx_mean,
        Qy_mean,
        Qx_std,
        Qy_std,
        diffusion_index,
    ])

    return FMA_chunk

def combine_FMA_chunks(chunk_dir, general_file, out_file, expected_chunks=None):

    files = sorted(glob.glob(os.path.join(chunk_dir, general_file)))

    if len(files) == 0:
        raise RuntimeError(f"No chunk files found in {chunk_dir}")

    if expected_chunks is not None and len(files) != expected_chunks:
        raise ValueError(
            f"Expected {expected_chunks} chunks, found {len(files)}"
        )

    with np.load(files[0]) as d:
        n_part = int(d["n_part"])

    FMA_RO = np.full((n_part, 5), np.nan)
    covered = np.zeros(n_part, dtype=bool)

    for f in files:
        with np.load(f) as d:
            start = int(d["start"])
            stop = int(d["stop"])
            FMA_chunk = d["FMA_chunk"]

        print(f"loading {f}: {start}:{stop}, shape={FMA_chunk.shape}")

        if not (0 <= start < stop <= n_part):
            raise ValueError(f"Invalid particle range in {f}")

        if FMA_chunk.shape != (stop - start, 5):
            raise ValueError(f"Shape mismatch in {f}")

        if np.any(covered[start:stop]):
            raise ValueError(f"Overlapping particle indices in {f}")

        FMA_RO[start:stop, :] = FMA_chunk
        covered[start:stop] = True

    missing = np.count_nonzero(~covered)
    print(f"Missing particles: {missing}")

    if missing:
        raise ValueError("Some particle chunks are missing")

    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    np.save(out_file, FMA_RO)

    print(f"Saved combined FMA to {out_file}")

    return FMA_RO

############################################################################################
#################################### Moment Calculation ####################################
############################################################################################

# scales from symplectic scaling
def moment_partial_sums_from_torch(zt, scales):
    """
    zt: torch tensor, shape (N_chunk, 6)
    returns partial sums needed to combine globally.
    """
    device = zt.device
    dtype = zt.dtype

    scales_t = torch.as_tensor(scales, dtype=dtype, device=device).reshape(1, 6)
    u = zt / scales_t

    p = u[:, :3]
    q = u[:, 3:]

    partial = {
        "N": zt.shape[0],
        "sum_q": torch.sum(q, dim=0).detach().cpu().numpy(),
        "sum_p": torch.sum(p, dim=0).detach().cpu().numpy(),
        "sum_q2": torch.sum(q**2, dim=0).detach().cpu().numpy(),
        "sum_p2": torch.sum(p**2, dim=0).detach().cpu().numpy(),
        "sum_qp": torch.sum(q * p, dim=0).detach().cpu().numpy(),
    }

    return partial

def moment_rollout_chunk(
    sympnet,
    M,
    Data,
    scales,
    start_traj, stop_traj,
    N_turn,
    dtype,
    device,
):

    M_torch = torch.tensor(M, dtype=dtype, device=device)

    z0_chunk = Data[:, start_traj:stop_traj]

    zt = torch.tensor(
        z0_chunk.T,
        dtype=dtype,
        device=device,
    )

    B = stop_traj - start_traj

    sum_q = np.zeros((N_turn, 3))
    sum_p = np.zeros((N_turn, 3))
    sum_q2 = np.zeros((N_turn, 3))
    sum_p2 = np.zeros((N_turn, 3))
    sum_qp = np.zeros((N_turn, 3))
    N_arr = np.full(N_turn, B, dtype=np.int64)

    sympnet.eval()

    with torch.no_grad():
        for i in range(N_turn):
            partial = moment_partial_sums_from_torch(zt, scales)

            sum_q[i] = partial["sum_q"]
            sum_p[i] = partial["sum_p"]
            sum_q2[i] = partial["sum_q2"]
            sum_p2[i] = partial["sum_p2"]
            sum_qp[i] = partial["sum_qp"]

            if i < N_turn - 1:
                zL = zt @ M_torch.T
                zt = sympnet(zL)

    return {
        "start_traj": start_traj,
        "stop_traj": stop_traj,
        "N": N_arr,
        "sum_q": sum_q,
        "sum_p": sum_p,
        "sum_q2": sum_q2,
        "sum_p2": sum_p2,
        "sum_qp": sum_qp,
    }

def combine_emittance_chunks(chunk_dir, general_file, out_file):
    files = sorted(glob.glob(os.path.join(chunk_dir, general_file)))

    if len(files) == 0:
        raise RuntimeError("No emittance chunk files found.")

    first = np.load(files[0])
    N_turn = first["sum_q"].shape[0]

    N_total = np.zeros(N_turn)
    sum_q = np.zeros((N_turn, 3))
    sum_p = np.zeros((N_turn, 3))
    sum_q2 = np.zeros((N_turn, 3))
    sum_p2 = np.zeros((N_turn, 3))
    sum_qp = np.zeros((N_turn, 3))

    for f in files:
        d = np.load(f)

        N_total += d["N"]
        sum_q += d["sum_q"]
        sum_p += d["sum_p"]
        sum_q2 += d["sum_q2"]
        sum_p2 += d["sum_p2"]
        sum_qp += d["sum_qp"]

    mean_q = sum_q / N_total[:, None]
    mean_p = sum_p / N_total[:, None]

    avg_q2 = sum_q2 / N_total[:, None] - mean_q**2
    avg_p2 = sum_p2 / N_total[:, None] - mean_p**2
    avg_qp = sum_qp / N_total[:, None] - mean_q * mean_p

    emit = np.sqrt(np.maximum(avg_q2 * avg_p2 - avg_qp**2, 0.0))

    np.save(out_file, emit)
    print(f"Saved combined emittance to {out_file}")
    return emit

##### edited calculation: #####
# scales from symplectic scaling
def moment_partial_sums_from_torch2(zt):
    """
    Numerically stable centered moments.

    zt: (N_chunk, 6)
        Symplectically scaled coordinates in
        [px, py, dp, x, y, z] ordering.

    Returns centered moment statistics for merging.
    """

    # Return to physical coordinates
    u = zt

    p = u[:, :3]
    q = u[:, 3:]

    mean_q = q.mean(dim=0)
    mean_p = p.mean(dim=0)

    qc = q - mean_q
    pc = p - mean_p

    return {
        "N": zt.shape[0],
        "mean_q": mean_q.cpu().numpy(),
        "mean_p": mean_p.cpu().numpy(),
        "Mqq": torch.sum(qc * qc, dim=0).cpu().numpy(),
        "Mpp": torch.sum(pc * pc, dim=0).cpu().numpy(),
        "Mqp": torch.sum(qc * pc, dim=0).cpu().numpy(),
    }

def moment_rollout_chunk2(
    sympnet,
    M,
    Data,
    start_traj, stop_traj,
    N_turn,
    dtype,
    device,
):

    M_torch = torch.tensor(M, dtype=dtype, device=device)

    z0_chunk = Data[:, start_traj:stop_traj]

    zt = torch.tensor(
        z0_chunk.T,
        dtype=dtype,
        device=device,
    )

    B = stop_traj - start_traj

    mean_q = np.zeros((N_turn, 3))
    mean_p = np.zeros((N_turn, 3))
    Mqq = np.zeros((N_turn, 3))
    Mpp = np.zeros((N_turn, 3))
    Mqp = np.zeros((N_turn, 3))
    N_arr = np.full(N_turn, B, dtype=np.int64)

    sympnet.eval()

    with torch.no_grad():
        for i in range(N_turn):
            partial = moment_partial_sums_from_torch2(zt)

            mean_q[i] = partial["mean_q"]
            mean_p[i] = partial["mean_p"]
            Mqq[i] = partial["Mqq"]
            Mpp[i] = partial["Mpp"]
            Mqp[i] = partial["Mqp"]

            if i < N_turn - 1:
                zL = zt @ M_torch.T
                zt = sympnet(zL)

    return {
        "start_traj": start_traj,
        "stop_traj": stop_traj,
        "N": N_arr,
        "mean_q": mean_q,
        "mean_p": mean_p,
        "Mqq": Mqq,
        "Mpp": Mpp,
        "Mqp": Mqp,
    }


@torch.no_grad()
def moment_rollout_chunk3(
    sympnet,
    M,
    Data,
    start_traj,
    stop_traj,
    N_turn,
    dtype,
    device,
    scales=None,
):
    M_torch = torch.as_tensor(
        M, dtype=dtype, device=device
    )

    z0_chunk = Data[:, start_traj:stop_traj]

    zt = torch.as_tensor(
        z0_chunk.T, dtype=dtype, device=device
    ).clone()

    B = zt.shape[0]

    # Store statistics on GPU.
    # Each array is (N_turn, 3).
    mean_q = torch.empty(
        (N_turn, 3), dtype=dtype, device=device
    )
    mean_p = torch.empty_like(mean_q)
    Mqq = torch.empty_like(mean_q)
    Mpp = torch.empty_like(mean_q)
    Mqp = torch.empty_like(mean_q)

    if scales is not None:
        scales_t = torch.as_tensor(
            scales, dtype=dtype, device=device
        ).reshape(1, 6)
    else:
        scales_t = None

    sympnet.eval()

    for i in range(N_turn):

        # Undo symplectic scaling for physical moments
        u = zt if scales_t is None else zt / scales_t

        p = u[:, :3]
        q = u[:, 3:]

        mq = q.mean(dim=0)
        mp = p.mean(dim=0)

        qc = q - mq
        pc = p - mp

        mean_q[i] = mq
        mean_p[i] = mp

        Mqq[i] = (qc * qc).sum(dim=0)
        Mpp[i] = (pc * pc).sum(dim=0)
        Mqp[i] = (qc * pc).sum(dim=0)

        if i < N_turn - 1:
            zt = zt @ M_torch.T
            zt = sympnet(zt)

    # Transfer all results once, after the rollout
    return {
        "start_traj": start_traj,
        "stop_traj": stop_traj,
        "N": np.full(N_turn, B, dtype=np.int64),
        "mean_q": mean_q.cpu().numpy(),
        "mean_p": mean_p.cpu().numpy(),
        "Mqq": Mqq.cpu().numpy(),
        "Mpp": Mpp.cpu().numpy(),
        "Mqp": Mqp.cpu().numpy(),
    }


@torch.no_grad()
def moment_rollout_chunk3_hybrid(
    sympnet,
    M4,
    Mz,
    Data,
    start_traj,
    stop_traj,
    N_turn,
    dtype,
    device,
    scales,
    k_rf,
    hybrid_baseline_fn
):
    M4_torch = torch.as_tensor(
        M4, dtype=dtype, device=device
    )

    Mz_torch = torch.as_tensor(
        Mz, dtype=dtype, device=device
    )

    scales_torch = torch.as_tensor(
        scales, dtype=dtype, device=device
    ).reshape(6)

    # Data: (6, N_particles), scaled
    z0_chunk = Data[:, start_traj:stop_traj]

    # (N_chunk, 6)
    zt = torch.as_tensor(
        z0_chunk.T, dtype=dtype, device=device
    ).clone()

    B = zt.shape[0]

    # Keep all moment buffers on GPU
    mean_q = torch.empty(
        (N_turn, 3), dtype=dtype, device=device
    )
    mean_p = torch.empty_like(mean_q)
    Mqq = torch.empty_like(mean_q)
    Mpp = torch.empty_like(mean_q)
    Mqp = torch.empty_like(mean_q)

    sympnet.eval()

    #########
    fraction_out = torch.empty(
        N_turn, dtype=dtype, device=device
    )

    max_abs_z = torch.empty(
        N_turn, dtype=dtype, device=device
    )

    z_max = torch.pi / k_rf
    dp_max = 1.803e-3
    #########

    for i in range(N_turn):

        # Convert scaled -> physical coordinates
        u = zt / scales_torch

        #########
        z = u[:, 5]
        dp = u[:, 2]

        inside = (
            (torch.abs(z) <= z_max)
            &
            (
                torch.abs(dp)
                <= dp_max * torch.cos(k_rf * z / 2)
            )
        )

        fraction_out[i] = (~inside).double().mean()
        max_abs_z[i] = torch.abs(z).max()
        #########

        p = u[:, :3]   # [px, py, dp]
        q = u[:, 3:]   # [x, y, z]

        mq = q.mean(dim=0)
        mp = p.mean(dim=0)

        qc = q - mq
        pc = p - mp

        mean_q[i] = mq
        mean_p[i] = mp

        Mqq[i] = (qc * qc).sum(dim=0)
        Mpp[i] = (pc * pc).sum(dim=0)
        Mqp[i] = (qc * pc).sum(dim=0)

        if i < N_turn - 1:

            # Hybrid analytical reference map
            z_baseline = hybrid_baseline_fn(
                zt,
                M4_torch,
                Mz_torch,
                scales_torch,
                k_rf,
            )

            # Learned nonlinear correction
            zt = sympnet(z_baseline)
            # zt = z_baseline

    # Transfer results to CPU once
    return {
        "start_traj": start_traj,
        "stop_traj": stop_traj,
        "N": np.full(N_turn, B, dtype=np.int64),
        "mean_q": mean_q.cpu().numpy(),
        "mean_p": mean_p.cpu().numpy(),
        "Mqq": Mqq.cpu().numpy(),
        "Mpp": Mpp.cpu().numpy(),
        "Mqp": Mqp.cpu().numpy(),
        "fraction_out": fraction_out.cpu().numpy(),
        "max_abs_z": max_abs_z.cpu().numpy(),
    }



def combine_emittance_chunks2(chunk_dir, general_file, out_file):
    files = sorted(glob.glob(os.path.join(chunk_dir, general_file)))

    if not files:
        raise RuntimeError("No emittance chunk files found.")

    first = np.load(files[0])
    N_turn = first["mean_q"].shape[0]

    N = np.zeros((N_turn, 1), dtype=np.float64)
    mean_q = np.zeros((N_turn, 3), dtype=np.float64)
    mean_p = np.zeros((N_turn, 3), dtype=np.float64)

    Mqq = np.zeros((N_turn, 3), dtype=np.float64)
    Mpp = np.zeros((N_turn, 3), dtype=np.float64)
    Mqp = np.zeros((N_turn, 3), dtype=np.float64)

    for file in files:
        with np.load(file) as d:
            Nb = np.asarray(d["N"], dtype=np.float64).reshape(-1, 1)

            qb = np.asarray(d["mean_q"], dtype=np.float64)
            pb = np.asarray(d["mean_p"], dtype=np.float64)

            Nnew = N + Nb

            dq = qb - mean_q
            dp = pb - mean_p

            factor = N * Nb / Nnew

            Mqq += d["Mqq"] + factor * dq**2
            Mpp += d["Mpp"] + factor * dp**2
            Mqp += d["Mqp"] + factor * dq * dp

            mean_q += (Nb / Nnew) * dq
            mean_p += (Nb / Nnew) * dp

            N = Nnew

    var_q = Mqq / N
    var_p = Mpp / N
    cov_qp = Mqp / N

    # Normalized covariance determinant
    rho = cov_qp / np.sqrt(var_q * var_p)
    rho = np.clip(rho, -1.0, 1.0)

    emit = np.sqrt(var_q * var_p) * np.sqrt(
        np.maximum(1.0 - rho**2, 0.0)
    )

    np.savez(out_file, 
             emit = emit, 
             var_q = var_q, 
             var_p = var_p, 
             cov_qp = cov_qp, 
             rho = rho)
    print(f"Saved combined emittance to {out_file}")

    return emit, var_q, var_p, cov_qp, rho

def combine_bucket_diagnostics(chunk_dir, n_id):

    files = sorted(glob.glob(
        os.path.join(
            chunk_dir,
            f"moment_scaled_rsnn_chunk*_{n_id}.npz"
        )
    ))

    if not files:
        raise RuntimeError("No chunk files found")

    total_out = None
    total_N = None
    max_abs_z = None

    for file in files:
        print(file)
        with np.load(file) as d:

            fraction = d["fraction_out"]
            zmax = d["max_abs_z"]
            N = d["N"]

            if total_out is None:
                total_out = np.zeros_like(
                    fraction, dtype=np.float64
                )
                total_N = np.zeros_like(
                    fraction, dtype=np.float64
                )
                max_abs_z = np.full_like(
                    zmax, -np.inf, dtype=np.float64
                )

            total_out += fraction * N
            total_N += N

            max_abs_z = np.maximum(
                max_abs_z, zmax
            )

    fraction_out = total_out / total_N

    return fraction_out, max_abs_z, total_N


##### MLP calculation: #####
def moment_partial_sums_mlp(zt):
    """
    zt: torch tensor, shape (N_chunk, 6)
    Physical coordinates ordered as:
    [px, py, dp, x, y, z]
    """
    p = zt[:, :3]
    q = zt[:, 3:]

    return {
        "N": zt.shape[0],
        "sum_q": torch.sum(q, dim=0).cpu().numpy(),
        "sum_p": torch.sum(p, dim=0).cpu().numpy(),
        "sum_q2": torch.sum(q**2, dim=0).cpu().numpy(),
        "sum_p2": torch.sum(p**2, dim=0).cpu().numpy(),
        "sum_qp": torch.sum(q * p, dim=0).cpu().numpy(),
    }

def moment_rollout_chunk_mlp(
    mlp,
    M,
    Data,
    X_mean,
    X_std,
    Delta_mean,
    Delta_std,
    start_traj,
    stop_traj,
    N_turn,
    dtype,
    device,
):
    M_torch = torch.as_tensor(M, dtype=dtype, device=device)

    # Normalization statistics from the training checkpoint
    X_mean = torch.as_tensor(X_mean, dtype=dtype, device=device)
    X_std = torch.as_tensor(X_std, dtype=dtype, device=device)
    Delta_mean = torch.as_tensor(Delta_mean, dtype=dtype, device=device)
    Delta_std = torch.as_tensor(Delta_std, dtype=dtype, device=device)

    zt = torch.as_tensor(
        Data[:, start_traj:stop_traj].T,
        dtype=dtype,
        device=device,
    )

    B = zt.shape[0]

    sum_q = np.zeros((N_turn, 3))
    sum_p = np.zeros((N_turn, 3))
    sum_q2 = np.zeros((N_turn, 3))
    sum_p2 = np.zeros((N_turn, 3))
    sum_qp = np.zeros((N_turn, 3))
    N_arr = np.full(N_turn, B, dtype=np.int64)

    mlp.eval()

    with torch.no_grad():
        for i in range(N_turn):

            partial = moment_partial_sums_mlp(zt)

            sum_q[i] = partial["sum_q"]
            sum_p[i] = partial["sum_p"]
            sum_q2[i] = partial["sum_q2"]
            sum_p2[i] = partial["sum_p2"]
            sum_qp[i] = partial["sum_qp"]

            if i < N_turn - 1:

                # Linear map in physical coordinates
                zL = zt @ M_torch.T

                # Standard normalization of MLP input
                zL_norm = (zL - X_mean) / X_std

                # Predict normalized nonlinear residual
                delta_norm = mlp(zL_norm)

                # Convert residual back to physical coordinates
                delta = delta_norm * Delta_std + Delta_mean

                # Complete one-turn prediction
                zt = zL + delta

    return {
        "start_traj": start_traj,
        "stop_traj": stop_traj,
        "N": N_arr,
        "sum_q": sum_q,
        "sum_p": sum_p,
        "sum_q2": sum_q2,
        "sum_p2": sum_p2,
        "sum_qp": sum_qp,
    }