import numpy as np
import torch

###################################################################################################
######################################## Scaling functions ########################################
###################################################################################################

# Assumes [p; q] ordering
# Data is arranged as [N_turn, N_var, N_part]
def symplectic_scaler(Data, dim = 3):
    ranges = np.max(Data, axis=(0, 2)) - np.min(Data, axis=(0, 2))

    # Avoid divide-by-zero
    eps = 1e-15
    ranges = np.maximum(ranges, eps)

    scales = np.ones(2 * dim)

    pairs = [(i, i + dim) for i in range(dim)]
    for ip, iq in pairs:
        Rp = ranges[ip]
        Rq = ranges[iq]

        a = np.sqrt(Rp / Rq)
        scales[iq] = a
        scales[ip] = 1.0 / a

    return scales, ranges

def transform_symplectic(Data, scales):
    return Data * scales[None, :, None]

def inverse_transform_symplectic(Data_scaled, scales):
    return Data_scaled / scales[None, :, None]

def delta_scales(X_train, y_train, dim = 3, eps=1e-15):
    """
    Pairwise scale for [px, py, dp, x, y, z].
    Pairs are (px,x), (py,y), (dp,z).
    """
    pairs = [(i, i + dim) for i in range(dim)]

    with torch.no_grad():
        delta_true = y_train - X_train

        pair_scales = torch.ones(
            (1, X_train.shape[1]),
            dtype=X_train.dtype,
            device=X_train.device,
        )

        for ip, iq in pairs:
            pair_rms = torch.sqrt(
                torch.mean(delta_true[:, ip]**2 + delta_true[:, iq]**2)
            )
            pair_rms = torch.clamp(pair_rms, min=eps)

            pair_scales[:, ip] = pair_rms
            pair_scales[:, iq] = pair_rms

    return pair_scales

############################################################################################
######################################## ML Dataset ########################################
############################################################################################

# Control how much data to put into learning the map
# [N_turn, N_var, N_part]
# Keep a fraction number of turns and particles, we don't need all of it since:
#  Turns are cyclic (will come back to (near the) same point again)
#  Choice particles, don't need every point in phase space
#  Less data == Less time to learn the same map
# Returns Data of size [N_samples = N_turn*N_part, N_var]
def ML_Dataset(Data, start_traj, skip_traj, turns_train, dim = 3, device=torch.device("cpu"), dtype=torch.double, split_ratio = .8, idx = None):
    """
    Data [turn_number, variable_number, particle_number]
        variable_number: prepared using len([p1,p2...pn, x1,x2...xn])
    When choosing particles and number of turns to sample from Data for ML training:
        start_traj: starting trajectory from Data
        skip_traj: skips every (skip_traj) from Data
        turns_train: Number of turns to use from Data
    device: cpu or gpu
    dtype: torch type
    idx [turn_number]: 
        if None, creates a random list of numbers up to (turn_number) to randomize ML data
        if function already called before, use the same idx for every other call
    """

    N_turn, N_var, N_traj = Data.shape

    traj_idx = np.arange(start_traj, N_traj, skip_traj)
    
    X = Data[:turns_train - 1, :, traj_idx]
    Y = Data[1:turns_train,     :, traj_idx]
    
    X = np.moveaxis(X, 1, -1).reshape(-1, 2 * dim)
    Y = np.moveaxis(Y, 1, -1).reshape(-1, 2 * dim)
    
    print("Original Data Shape:", Data.shape)
    print("Original Data Amount:", (N_traj*N_turn, N_var))
    print("Data Usage in:", X.shape)

    X_np = torch.from_numpy(X).to(device=device, dtype=dtype)
    Y_np = torch.from_numpy(Y).to(device=device, dtype=dtype)
    
    # Train-test-split using PyTorch
    if idx is None:
        idx = torch.randperm(X_np.shape[0])
    split = int(split_ratio * X_np.shape[0])
    X_train, X_test = X_np[idx[:split]], X_np[idx[split:]]
    Y_train, Y_test = Y_np[idx[:split]], Y_np[idx[split:]]
    
    Delta_train = Y_train - X_train
    Delta_test  = Y_test  - X_test
    
    return X_train, X_test, Y_train, Y_test, Delta_train, Delta_test, idx

def transform_symplectic_numpy(Data, scales):
    return Data * scales[None, :]

def inverse_transform_symplectic_numpy(Data, scales):
    return Data / scales[None, :]

def transform_symplectic_ML(Data, scales):
    return Data.cpu().numpy() * scales[None, :]

def inverse_transform_symplectic_ML(Data, scales):
    return Data.cpu().numpy() / scales[None, :]

############################################################################################
######################################## ML Training #######################################
############################################################################################

# Evaluation
def evaluate_delta_rmse(
    model,
    X,
    Y,
    delta_scale,
    batch_size=4096,
    coord_weights=None,
):
    was_training = model.training
    model.eval()

    if coord_weights is None:
        coord_weights = torch.ones(
            X.shape[1], dtype=X.dtype, device=X.device
        )
    else:
        coord_weights = torch.as_tensor(
            coord_weights, dtype=X.dtype, device=X.device
        )

    squared_error_sum = torch.zeros(
        X.shape[1], dtype=X.dtype, device=X.device
    )

    with torch.no_grad():
        for lo in range(0, X.shape[0], batch_size):
            hi = min(lo + batch_size, X.shape[0])

            Xb = X[lo:hi]
            Yb = Y[lo:hi]

            Y_pred = model(Xb)

            err_norm = (Y_pred - Yb) / delta_scale

            squared_error_sum += err_norm.square().sum(dim=0)

    model.train(was_training)

    mse_comp = squared_error_sum / X.shape[0]

    comp_rmse = torch.sqrt(mse_comp)

    rmse = torch.sqrt(mse_comp.mean())

    weighted_rmse = torch.sqrt(
        (coord_weights * mse_comp).sum()
        / coord_weights.sum()
    )

    return (
        rmse.item(),
        comp_rmse.cpu().numpy(),
        weighted_rmse.item(),
    )

# Train sympnet using X_train, y_train
def train_NN(sympnet, X_train, y_train, N_epochs, lr, criterion, losses, timestep = 1, print_every = 100):
    """
    sympnet: SNN model to train from strupnet
    X_train, y_train (N_samples, variable number): from Prepare_ML_Data
    N_epochs: Number of epochs to train
    lr: initial learning rate
    criterion (func): evaluation of loss
    losses [N_loss]: 
        ([]) if starting out
        (losses) if want to keep training
    timestep: time frame of SNN (usually 1)
    print_every: print loss every (print_every)th turn
    """
    
    optimizer = torch.optim.Adam(sympnet.parameters(), lr=lr)
    loss_old = 100
    for epoch in range(N_epochs):
        
        # predict one timestep into the future
        optimizer.zero_grad()
        y_pred = sympnet(X_train, timestep)
        
        # evaluate loss and backpropogation
        loss = criterion(y_pred, y_train)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()

        if (epoch + 1) % print_every == 0:
            print(f"epoch: {epoch + 1}, loss: {loss.item():.4e}")
            if loss > loss_old:
                # update learning rate
                lr *= .5
                print("New learning rate:", lr)
                optimizer = torch.optim.Adam(sympnet.parameters(), lr=lr)
            loss_old = loss

    return losses

# Train sympnet using delta
def train_NN_delta(
    model,
    X_train,
    Y_train,
    X_test,
    Y_test,
    delta_scale,
    N_epochs,
    opt,
    scheduler=None,
    losses = None,
    epochs_start=0,
    print_every=100,
    batch_size=1024,
    eval_batch_size=4096,
    coord_weights = None,
):
    if losses is None:
        losses = []
    N = X_train.shape[0]

    if coord_weights is None:
        coord_weights = torch.ones(X_train.shape[1], dtype=X_train.dtype, device=X_train.device)

    for epoch in range(1, N_epochs + 1):
        perm = torch.randperm(N, device=X_train.device)

        epoch_loss_sum = 0.0
        n_seen = 0

        for lo in range(0, N, batch_size):
            idx = perm[lo:lo + batch_size]

            Xb = X_train[idx]
            Yb = Y_train[idx]

            Y_pred = model(Xb)

            Delta_true_b = Yb - Xb
            Delta_pred_b = Y_pred - Xb

            err_norm = (Delta_pred_b - Delta_true_b) / delta_scale
            # loss = torch.mean(err_norm**2)
            loss = (
                (coord_weights * err_norm.square()).sum(dim=1)
                / coord_weights.sum()
            ).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

            bs = Xb.shape[0]
            epoch_loss_sum += loss.item() * bs
            n_seen += bs

        epoch_loss = epoch_loss_sum / n_seen
        losses.append(epoch_loss)

        epoch_print = epochs_start + epoch

        if epoch % print_every == 0 or epoch == 1:
            train_rmse, train_comp, train_weighted_rmse = evaluate_delta_rmse(
                model,
                X_train,
                Y_train,
                delta_scale,
                batch_size=eval_batch_size,
                coord_weights=coord_weights,
            )

            test_rmse, test_comp, test_weighted_rmse = evaluate_delta_rmse(
                model,
                X_test,
                Y_test,
                delta_scale,
                batch_size=eval_batch_size,
                coord_weights=coord_weights,
            )

            if scheduler is not None:
                scheduler.step(test_weighted_rmse)

            print(
                "Learning rate:",
                opt.param_groups[0]["lr"],
                )

            print(
                epoch_print,
                "loss:",
                epoch_loss,
                "train normalized Delta RMSE:",
                train_rmse,
                "test normalized Delta RMSE:",
                test_rmse,
                flush=True,
                )
            print(
                epoch_print,
                "loss:", epoch_loss,
                "train normalized Delta RMSE:", train_rmse,
                "test normalized Delta RMSE:", test_rmse,
                "train weighted RMSE:", train_weighted_rmse,
                "test weighted RMSE:", test_weighted_rmse,
                flush=True,
            )

            print("train component:")
            print(train_comp)

            print("test component:")
            print(test_comp)
            print()
                    
    return losses, train_rmse, train_comp, test_rmse, test_comp, opt

############################################################################################
##################### Symplecticity Check and Jacobian Calculation #########################
############################################################################################

# Assumes PSNN
def psnn_jacobian_at(
    model,
    z0=None,
    dim=3,
    dtype=torch.double,
    device="cpu",
    timestep=1,
):
    if z0 is None:
        z0 = torch.zeros(2 * dim, dtype=dtype, device=device)

    z0 = z0.detach().clone().to(device=device, dtype=dtype)
    z0.requires_grad_(True)

    model.eval()

    def f_single(z):
        return model(z.unsqueeze(0), dt=timestep).squeeze(0)

    J = torch.autograd.functional.jacobian(f_single, z0)

    return J.detach().cpu().numpy()

def symplectic_matrix(dim):
    S = np.zeros((2 * dim, 2 * dim))
    S[:dim, dim:] = -np.eye(dim)
    S[dim:, :dim] =  np.eye(dim)
    return S

# A = Jacobian, J = Symplectic Matrix
def symplectic_defect(A, J):
    return torch.linalg.norm(A.T @ J @ A - J).item()

def make_F_torch(model, dt=1.0):
    model.eval()

    def F_torch(z):
        z_row = z.reshape(1, -1)
        y_row = model(z_row, dt=dt)
        return y_row.reshape(-1)

    return F_torch

def compute_defects(F_torch, X, dtype, device, N_check = 500):
    defects = []
    idx_check = np.random.choice(X.shape[0], size=N_check, replace=False)

    for i in idx_check:        
        x = X[i].detach().clone().to(dtype=dtype, device=device)
        x.requires_grad_(True)

        JF = torch.autograd.functional.jacobian(F_torch, x)

        defects.append(symplectic_defect(JF))

    return np.array(defects)

############################################################################################
######################################## ML Rollout ########################################
############################################################################################

def rollout_1step(sympnet, z0, N_turn, dtype, device):
    """
    sympnet: trained SNN model
    z0 [variable_number, particle_number]: initial trajectory(ies)
    N_turn: Number of turns to roll out
    device: cpu or gpu
    dtype: torch type
    """
    
    N_var, N_part = z0.shape
    z = np.zeros((N_turn, N_var, N_part)) # change to np.zeros((N_turn, N_part, N_var)) to get rid of .T 
    z[0] = z0
    zt = torch.tensor(z0, dtype = dtype, device=device).T

    # Rollout for each particle
    sympnet.eval()
    with torch.no_grad():
        for i in range(1, N_turn):
            zt = sympnet(zt)
            z[i] = zt.T.cpu().numpy()
    return z

def rollout_1step_strupnet(sympnet, z0, N_turn, dtype, device, dt):
    """
    sympnet: trained SNN model
    z0 [variable_number, particle_number]: initial trajectory(ies)
    N_turn: Number of turns to roll out
    device: cpu or gpu
    dtype: torch type
    """
    
    N_var, N_part = z0.shape
    z = np.zeros((N_turn, N_var, N_part)) # change to np.zeros((N_turn, N_part, N_var)) to get rid of .T 
    z[0] = z0
    zt = torch.tensor(z0, dtype = dtype, device=device).T

    # Rollout for each particle
    sympnet.eval()
    with torch.no_grad():
        for i in range(1, N_turn):
            zt = sympnet(zt, dt)
            z[i] = zt.T.cpu().numpy()
    return z

def rollout_2step(sympnet, M, z0, N_turn, dtype, device):
    """
    sympnet: trained SNN model
    z0 [variable_number, particle_number]: initial trajectory(ies)
    N_turn: Number of turns to roll out
    device: cpu or gpu
    dtype: torch type
    """
    
    N_var, N_part = z0.shape
    z = np.zeros((N_turn, N_var, N_part)) # change to np.zeros((N_turn, N_part, N_var)) to get rid of .T 
    z[0] = z0
    
    M_torch = torch.tensor(M, dtype=dtype, device=device)
    zt = torch.tensor(z0, dtype = dtype, device=device).T

    # Rollout for each particle
    sympnet.eval()
    with torch.no_grad():
        for i in range(1, N_turn):
            zt = sympnet(zt @ M_torch.T)
            z[i] = zt.T.cpu().numpy()
    return z

def rollout_teacher_batch(
    model,
    M,
    z0,
    n_steps,
):
    """
    z0: torch tensor, shape (N_samples, 6)

    Returns:
        Phi_teacher^n_steps(z0)
        shape (N_samples, 6)
    """
    model.eval()

    M_torch = torch.as_tensor(
        M,
        dtype=z0.dtype,
        device=z0.device,
    )

    z = z0.clone()

    for _ in range(n_steps):
        z = model(z @ M_torch.T)

    return z