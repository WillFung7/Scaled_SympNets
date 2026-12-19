import numpy as np
import torch
import PyNAFF
import glob
import os

############################################################################################
########################################## FMA ############################################
############################################################################################

def fma_xy_from_windows(x1, y1, x2, y2):
    N = len(x1)
    Qx1, Qy1, Qx2, Qy2 = 0, 0, 0, 0

    if not np.isnan(x1).any() and not np.isnan(y1).any():
        Qx1 = PyNAFF.naff(x1 - np.mean(x1), turns=N)[0, 1]
        Qy1 = PyNAFF.naff(y1 - np.mean(y1), turns=N)[0, 1]

    if not np.isnan(x2).any() and not np.isnan(y2).any():
        Qx2 = PyNAFF.naff(x2 - np.mean(x2), turns=N)[0, 1]
        Qy2 = PyNAFF.naff(y2 - np.mean(y2), turns=N)[0, 1]

    return Qx1, Qy1, abs(Qx2 - Qx1), abs(Qy2 - Qy1)


# Data: [N_var, N_traj]
def compute_fma_chunk(
    model, M, Data,
    start_traj, stop_traj, # Per chunk
    N_turns, Nw,
    dtype, device,
):
    N_var, N_part = Data.shape
    assert N_turns >= 2 * Nw
    assert 0 <= start_traj < stop_traj <= N_part

    B = stop_traj - start_traj
    FMA_chunk = np.full((B, 4), np.nan)

    M_torch = torch.tensor(M, dtype=dtype, device=device)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print(f"chunk {start_traj}:{stop_traj}", flush=True)

    zt = torch.tensor(
        Data[:, start_traj:stop_traj].T,
        dtype=dtype,
        device=device,
    )

    x1 = np.empty((Nw, B))
    y1 = np.empty((Nw, B))
    x2 = np.empty((Nw, B))
    y2 = np.empty((Nw, B))

    with torch.no_grad():
        for turn in range(N_turns):
            z_cpu = zt.detach().cpu().numpy()

            if turn < Nw:
                x1[turn, :] = z_cpu[:, 3]
                y1[turn, :] = z_cpu[:, 4]

            if turn >= N_turns - Nw:
                jj = turn - (N_turns - Nw)
                x2[jj, :] = z_cpu[:, 3]
                y2[jj, :] = z_cpu[:, 4]

            if turn < N_turns - 1:
                zL = zt @ M_torch.T
                zt = model(zL).detach()

    for j in range(B):
        Qx1, Qy1, dQx, dQy = fma_xy_from_windows(
            x1[:, j], y1[:, j],
            x2[:, j], y2[:, j],
        )
        FMA_chunk[j, :] = [Qx1, Qy1, dQx, dQy]

    del zt, x1, y1, x2, y2
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return FMA_chunk

def combine_FMA_chunks(chunk_dir, general_file):
    files = sorted(glob.glob(os.path.join(chunk_dir, general_file)))

    if len(files) == 0:
        raise RuntimeError(f"No chunk files found in {chunk_dir}")
    
    # Determine total particle count
    n_part = None
    for f in files:
        d = np.load(f)
        n_part = int(d["n_part"])
        break
    
    FMA_RO = np.full((n_part, 4), np.nan)
    
    # Combine chunks
    for f in files:
        d = np.load(f)
        start = int(d["start"])
        stop = int(d["stop"])
        FMA_chunk = d["FMA_chunk"]
    
        print(f"loading {f}: {start}:{stop}, shape={FMA_chunk.shape}")
    
        if FMA_chunk.shape[0] != stop - start:
            raise ValueError(f"Shape mismatch in {f}")
    
        FMA_RO[start:stop, :] = FMA_chunk
    
    missing = np.where(np.isnan(FMA_RO[:, 0]))[0]
    print(f"Missing particles: {len(missing)}")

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

def combine_emittance_chunks(chunk_dir, general_file):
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

    out_file = f"Moments_results/moments_scaled_rsnn_full_Nt{N_turn}.npy"
    np.save(out_file, emit)
    print(f"Saved combined emittance to {out_file}")
    return emit
