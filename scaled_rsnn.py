import numpy as np
import torch
import matplotlib.pyplot as plt
import random

seed = 3
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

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
        scale = scale.squeeze(0)

        W_scaled = self.W / scale

        JW = torch.cat(
            (
                -W_scaled[:, self.dim:],
                W_scaled[:, :self.dim],
            ),
            dim=1,
        )

        for j in range(self.width):

            s = z @ W_scaled[j] + self.b[j]

            amp = (
                dt
                * self.out_scale
                * self.a[j]
                * self.S_prime(s)
            )

            z = z + amp[:, None] * JW[j]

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
def input_scale(X_train, dim = 3):
    p_scale = X_train[:, :dim].std(dim=0).clamp_min(1e-12)
    q_scale = X_train[:, dim:].std(dim=0).clamp_min(1e-12)
    return p_scale, q_scale

# Output scaling

def output_scale(
    p_scale, q_scale, dim,
    X_train, Delta_train,
    n_layers=8, width=32,
    device=torch.device("cpu"),
    dtype=torch.double,
    os_min=1e-12,
    os_max=1e-5,
    os_N=29,
    coeff_init=1e-2,
    activation="tanh",
    batch_size=4096,
):
    os_arr = np.logspace(
        np.log10(os_min),
        np.log10(os_max),
        os_N
    )

    Xb = X_train[:batch_size]
    Db = Delta_train[:batch_size]

    with torch.no_grad():
        true_rms = torch.sqrt(
            torch.mean(Db**2, dim=0)
        ).cpu().numpy()

    score_arr = []
    pred_rms_arr = []

    for oscale in os_arr:

        torch.manual_seed(1234)

        model_temp = ScaledRSympNet(
            p_scale=p_scale,
            q_scale=q_scale,
            dim=dim,
            n_layers=n_layers,
            width=width,
            out_scale=float(oscale),
            coeff_init=coeff_init,
            activation=activation,
            dtype=dtype,
        ).to(device=device, dtype=dtype)

        with torch.no_grad():
            D0 = model_temp(Xb) - Xb

            pred_rms = torch.sqrt(
                torch.mean(D0**2, dim=0)
            ).cpu().numpy()

        # Component-wise relative mismatch
        relative = (
            pred_rms - true_rms
        ) / np.maximum(true_rms, 1e-20)

        score = np.mean(relative**2)

        score_arr.append(score)
        pred_rms_arr.append(pred_rms)

    score_arr = np.asarray(score_arr)
    pred_rms_arr = np.asarray(pred_rms_arr)

    names = ["px", "py", "dp", "x", "y", "z"]

    # fig, ax = plt.subplots(figsize=(8, 5))

    # for k, name in enumerate(names):
    #     ax.loglog(
    #         os_arr,
    #         pred_rms_arr[:, k] / max(true_rms[k], 1e-20),
    #         label=name,
    #     )

    # ax.axhline(1.0, color="black", ls="--")
    # ax.set_xlabel("out_scale")
    # ax.set_ylabel("Initial predicted / true residual RMS")
    # ax.legend()
    # ax.grid(True)
    # plt.show()

    best_i = np.argmin(score_arr)
    best_os = os_arr[best_i]

    print("Best out_scale:", best_os)
    print("Relative component RMS ratios:")
    print(dict(zip(names, pred_rms_arr[best_i] / true_rms)))

    return best_os
