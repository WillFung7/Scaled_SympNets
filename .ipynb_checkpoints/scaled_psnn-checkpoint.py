import numpy as np
import matplotlib.pyplot as plt
import torch

############################################################################################
########################################## P Layer #########################################
############################################################################################

# Symplectic Polynomial-Hamiltonian layer
# H(z) = out_scale * a * α(w^T z_scaled)
# z <- z + dt * out_scale * a * α'(s) * J (w / scale)
class Scaled_PLayer(torch.nn.Module): 
    def __init__(
        self,
        dim=3,
        min_degree=2,
        max_degree=2,
        out_scale=1e-9,
        coeff_init=1e-2,
        activation="tanh",
        dtype=torch.double,
    ):
        super().__init__()

        if min_degree < 1:
            raise ValueError("min_degree must be at least 1.")

        if max_degree < min_degree:
            raise ValueError("max_degree must be >= min_degree.")

        self.dim = dim
        self.min_degree = min_degree
        self.max_degree = max_degree
        self.out_scale = out_scale
        n_coeff = max_degree - min_degree + 1

        self.W = torch.nn.Parameter(
            torch.empty(2 * dim, dtype=dtype)
        )

        torch.nn.init.normal_(
            self.W,
            mean=0.0,
            std=1.0 / np.sqrt(2 * dim),
        )
        
        self.a = torch.nn.Parameter(coeff_init * torch.zeros(n_coeff, dtype=dtype))

        degrees = torch.arange(
            min_degree,
            max_degree + 1,
            dtype=dtype,
        )
        self.register_buffer("degrees", degrees)

    def polynomial_derivative(self, s):
        powers = s.unsqueeze(-1) ** (self.degrees - 1.0)
        
        return torch.sum(
            self.degrees * self.a * powers,
            dim=-1,
        )

    def forward(self, z, scale, dt=1.0):
        
        zn = z / scale
        s = zn @ self.W
        
        amp = dt * self.out_scale * self.polynomial_derivative(s)
        
        # grad_z H = out_scale * P'(s) * w/scale
        grad = amp.unsqueeze(-1) * (
            self.W.reshape(1, -1) / scale
        )
        
        # J_times_grad
        grad_p = grad[:, :self.dim]
        grad_q = grad[:, self.dim:]
        dz = torch.cat([-grad_q, grad_p], dim=1)
        z = z + dz
        return z

############################################################################################
########################################### PSNN ###########################################
############################################################################################

# Full Scaled PSNN
# Z = [p; q]
class ScaledPSympNet(torch.nn.Module):
    def __init__(
        self,
        p_scale,
        q_scale,
        dim=3,
        n_layers=8,
        min_degree=2,
        max_degree=2,
        out_scale=1e-9,
        coeff_init=1e-2,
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
            Scaled_PLayer(
                dim=dim,
                min_degree=min_degree,
                max_degree=max_degree,
                out_scale=out_scale,
                coeff_init=coeff_init,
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
def input_scale(X_train):
    p_scale = X_train[:, :3].std(dim=0).clamp_min(1e-12)
    q_scale = X_train[:, 3:].std(dim=0).clamp_min(1e-12)
    return p_scale, q_scale

# Output scaling
def output_scale(
    p_scale, q_scale, dim,
    X_train, Delta_train,
    n_layers=1,
    min_degree=2,
    max_degree=2,
    device=torch.device("cpu"), dtype=torch.double,
    os_min=1e-12, os_max=1e-7, os_N=11,
    coeff_init=1e-2,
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
        model_temp = ScaledPSympNet(
                p_scale=p_scale,
                q_scale=q_scale,
                dim=dim,
                n_layers=n_layers,
                min_degree=min_degree,
                max_degree=max_degree,
                out_scale=oscale,
                coeff_init=coeff_init,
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
