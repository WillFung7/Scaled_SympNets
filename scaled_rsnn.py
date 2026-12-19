import numpy as np
import torch
import matplotlib.pyplot as plt

############################################################################################
########################################## R Layer #########################################
############################################################################################

# Symplectic Ridge-Hamiltonian layer
# H(z) = out_scale * a * α(w^T z_scaled + b)
# z <- z + dt * out_scale * a * α'(s) * J (w / scale)
class Scaled_RLayer(torch.nn.Module): 
    def __init__(
        self,
        dim=3,
        width=32,
        out_scale=1e-9,
        coeff_init=1e-2,
        activation="tanh",
        dtype=torch.double,
    ):
        super().__init__()

        self.dim = dim
        self.width = width
        self.out_scale = out_scale
        self.activation = activation

        self.W = torch.nn.Parameter(torch.empty(width, 2 * dim, dtype=dtype))
        self.b = torch.nn.Parameter(torch.zeros(width, dtype=dtype))
        self.a = torch.nn.Parameter(coeff_init * torch.randn(width, dtype=dtype))

        # xavier weight initilization
        torch.nn.init.xavier_uniform_(self.W)

    def S_prime(self, s):
        if self.activation == "tanh":
            return torch.tanh(s)
        elif self.activation == "sigmoid":
            return torch.sigmoid(s)
        elif self.activation == "softplus":
            return torch.nn.functional.softplus(s)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, z, scale, dt=1.0):
        for j in range(self.width):
            zn = z / scale

            wj = self.W[j]
            bj = self.b[j]
            aj = self.a[j]

            s = zn @ wj + bj
            amp = dt * self.out_scale * aj * self.S_prime(s)

            # grad_z H = out_scale * a * S'(s) * (w / scale)
            grad = amp.reshape(-1, 1) * (wj.reshape(1, -1) / scale)

            # J_times_grad
            grad_p = grad[:, :self.dim]
            grad_q = grad[:, self.dim:]
            dz = torch.cat([-grad_q, grad_p], dim=1)
            z = z + dz

        return z

############################################################################################
########################################### RSNN ###########################################
############################################################################################

# Full Scaled RSNN
# Z = [p; q]
class ScaledRSympNet(torch.nn.Module):
    def __init__(
        self,
        p_scale,
        q_scale,
        dim=3,
        n_layers=8,
        width=32,
        out_scale=1e-9,
        coeff_init=1e-2,
        activation="tanh",
        dtype=torch.double,
    ):
        super().__init__()

        self.dim = dim

        full_scale = torch.cat([
            torch.as_tensor(p_scale, dtype=dtype).reshape(-1),
            torch.as_tensor(q_scale, dtype=dtype).reshape(-1),
        ])

        self.register_buffer("scale", full_scale.reshape(1, 2 * dim))

        self.layers = torch.nn.ModuleList([
            Scaled_RLayer(
                dim=dim,
                width=width,
                out_scale=out_scale,
                coeff_init=coeff_init,
                activation=activation,
                dtype=dtype,
            )
            for _ in range(n_layers)
        ])

    def forward(self, z, dt=1.0):
        for layer in self.layers:
            z = layer(z, self.scale, dt=dt)
        return z

############################################################################################
########################################## Scales ##########################################
############################################################################################

# Input scaling (p/q scaling)
def input_scale(X_train, dim=3):
    p_scale = X_train[:, :dim].std(dim=0).clamp_min(1e-12)
    q_scale = X_train[:, dim:].std(dim=0).clamp_min(1e-12)
    return p_scale, q_scale

# Output scaling
def output_scale(
    p_scale, q_scale, dim,
    X_train, Delta_train,
    n_layers=1, width=8,
    device=torch.device("cpu"), dtype=torch.double,
    os_min=1e-12, os_max=1e-7, os_N=11,
    coeff_init=1e-2,
    activation="tanh",
    batch_size=4096,
):
    assert os_min > 0 and os_max > 0

    os_arr = 10 ** np.linspace(np.log10(os_min), np.log10(os_max), os_N)

    # Use a subset so this is cheap
    Xb = X_train[:batch_size]
    Db = Delta_train[:batch_size]

    with torch.no_grad():
        delta_comp_rmse = torch.sqrt(torch.mean(Db**2, dim=0)).detach().cpu().numpy()
        delta_global_rmse = torch.sqrt(torch.mean(Db**2)).item()

    print("Delta train component RMSE:")
    print(delta_comp_rmse)
    print("Delta train global RMSE:", delta_global_rmse)

    score_arr = np.zeros(os_N)

    for i, oscale in enumerate(os_arr):
        model_temp = ScaledRSympNet(
                p_scale=p_scale,
                q_scale=q_scale,
                dim=dim,
                n_layers=n_layers,
                width=width,
                out_scale=oscale,
                coeff_init=coeff_init,
                activation=activation,
                dtype=dtype,
            ).to(device=device, dtype=dtype)

        model_temp.eval()
        with torch.no_grad():
            Y0 = model_temp(Xb)
            D0 = Y0 - Xb

            D0_RMSE = torch.sqrt(torch.mean(D0**2, dim=0)).detach().cpu().numpy() 
            score = np.linalg.norm((D0_RMSE - delta_global_rmse) / np.maximum(delta_global_rmse, 1e-20))
            
        score_arr[i] = score
    plt.plot(os_arr, score_arr, "-o")
    plt.xlabel("output scales")
    plt.xscale("log")
    plt.yscale("log")
    plt.show()
    best_i = np.argmin(score_arr)
    best_os = os_arr[best_i]
    return best_os

############################################################################################
########################################## Loader ##########################################
############################################################################################


def load_scaled_rsnn(
    checkpoint_path,
    device="cpu",
):
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint["model_config"]

    dtype_name = config.get("dtype", "float64")

    if dtype_name == "float64":
        dtype = torch.float64
    elif dtype_name == "float32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    p_scale = checkpoint["p_scale"].to(
        device=device,
        dtype=dtype,
    )

    q_scale = checkpoint["q_scale"].to(
        device=device,
        dtype=dtype,
    )

    model = rsnn.ScaledRSympNet(
        p_scale=p_scale,
        q_scale=q_scale,
        dim=config["dim"],
        n_layers=config["n_layers"],
        width=config["width"],
        out_scale=config["out_scale"],
        activation=config["activation"],

        # This value only affects initial random coefficients.
        # The saved state_dict immediately overwrites them.
        coeff_init=config.get("coeff_init", 1e-2),

        dtype=dtype,
    ).to(
        device=device,
        dtype=dtype,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    M_linear = checkpoint["M_linear"].to(
        device=device,
        dtype=dtype,
    )

    delta_scale = checkpoint["delta_scale"].to(
        device=device,
        dtype=dtype,
    )

    return {
        "model": model,
        "M_linear": M_linear,
        "delta_scale": delta_scale,
        "dtype": dtype,
        "device": torch.device(device),
        "checkpoint": checkpoint,
    }
