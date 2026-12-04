"""Network ladder of the similarity-informed study (plan Section 3.2), PyTorch.

Every rung has the same dimensional interface:

    plant  (B, 17)        PLANT_KEYS of encoder.py, SI units, temperatures in deg C
    forcing (B, T, 4)     hourly G_abs (W/m2), T_amb (C), T_mains (C), g_L (-)
    ->  T_del (B, T)      delivery temperature (C), tempering bound T_mains <= T_del <= T_target
        profile (B, T, Z) storage temperatures on the zeta grid (C), top first

and the same core (static MLP -> FiLM-conditioned GRU over the year -> per-step heads). Only the
inside differs:

    N-D     log/standardized raw inputs, core predicts dimensional temperatures
    N-D+aug N-D trained on similarity-transformed copies (extensive inputs scaled by alpha; see train.py)
    N-S     fixed similarity encoder -> groups + normalized forcing -> core -> fixed decoder
    N-S+phys N-S with a profile non-increasing in zeta (cumulative softplus from the top)
    N-L     learned similarity: a log-linear layer whose exponent matrix is constrained to the null space of
            the inputs' dimension matrix (BuckiNet-style), so every learned group is dimensionless; forcing
            normalized as N-Pi
    N-Pi    generic units invariance: a Buckingham basis of the raw inputs with repeating variables
            A_c, m_L,nom, c_w and the mean absorbed irradiance (no model equations), forcing and
            temperatures normalized by the generic scales of that basis

Factorised ablations (review of 3 Dec 2026), each changing one piece of N-D or N-S:

    N-Dsfd  N-D's static inputs (17 log/standardized raw parameters) with N-S's normalized forcing and
            N-S's decoder (T_ref, Delta_T_L): N-S without the ten groups
    N-Sdd   N-S's groups and normalized forcing with N-D's fixed decoder (60 + 25 p): N-S without its decoder
    N-PiInv N-Pi with the day as time scale instead of t* = sqrt(m_L / G_ref), so every ratio, the forcing
            normalization and the decoder are unchanged by the matched-plant transformation: exact scale
            invariance from a generic basis, without the model's equations

The tempering bound is common to all rungs: T_del = T_m + (T_target - T_m) sigmoid(z), which is the
dimensional form of theta_del = theta_m + (1 - theta_m) sigmoid(z).
"""
from __future__ import annotations

import math

import torch
from torch import nn

WATER_CP = 4180.0
DAY = 86400.0
PLANT_KEYS = (
    "collector_area_m2", "collector_efficiency_factor", "ul_w_m2k", "collector_mass_flow_kg_s",
    "collector_cp_j_kgk", "primary_hot_pipe_conductance_w_k", "primary_return_pipe_conductance_w_k",
    "hx_effectiveness", "storage_loop_mass_flow_kg_s", "storage_mass_kg", "storage_loss_w_k",
    "interlayer_conductance_10_w_k", "charging_pipe_conductance_w_k", "process_pipe_conductance_w_k",
    "target_temp_c", "storage_limit_temp_c", "load_mass_flow_kg_s",
)
P = {k: i for i, k in enumerate(PLANT_KEYS)}
EXTENSIVE = (
    "collector_area_m2", "collector_mass_flow_kg_s", "primary_hot_pipe_conductance_w_k",
    "primary_return_pipe_conductance_w_k", "storage_loop_mass_flow_kg_s", "storage_mass_kg",
    "storage_loss_w_k", "interlayer_conductance_10_w_k", "charging_pipe_conductance_w_k",
    "process_pipe_conductance_w_k", "load_mass_flow_kg_s",
)
"""Inputs that scale with plant size at fixed groups (the matched-plant transformation)."""
EXTENSIVE_MASK = torch.tensor([k in EXTENSIVE for k in PLANT_KEYS])
LINEAR_KEYS = ("collector_efficiency_factor", "hx_effectiveness", "target_temp_c", "storage_limit_temp_c")
LOG_MASK = torch.tensor([k not in LINEAR_KEYS for k in PLANT_KEYS])
GROUP_KEYS = ("Phi_sys", "Psi_sys", "B_L", "kappa_s", "HT", "R_ch", "kappa_z_10", "Pi_p_ch", "Pi_p_L", "f_L_T")


# ---------------------------------------------------------------- similarity encoder (torch)


def encode(plant: torch.Tensor, forcing: torch.Tensor, dt: float = 3600.0):
    """Groups (B, 10), normalized forcing (B, T, 5) and scales (T_ref, Delta_T_L) from dimensional inputs.

    Same equations as encoder.encode (NumPy), evaluated on the hourly forcing the network receives.
    """
    g_abs, t_a, t_m, g_l = forcing.unbind(-1)
    p = {k: plant[:, i] for k, i in P.items()}
    steps = forcing.shape[1]
    period = steps * dt
    t_ref = t_m.mean(dim=1)
    d_t = p["target_temp_c"] - t_ref
    c_l = p["load_mass_flow_kg_s"] * WATER_CP
    h_abs = g_abs.sum(dim=1) * dt
    e_d = (c_l[:, None] * g_l * torch.clamp(p["target_temp_c"][:, None] - t_m, min=0.0)).sum(dim=1) * dt
    c_o = p["collector_mass_flow_kg_s"] * p["collector_cp_j_kgk"]
    c_ch = p["storage_loop_mass_flow_kg_s"] * WATER_CP
    area, ul, fp = p["collector_area_m2"], p["ul_w_m2k"], p["collector_efficiency_factor"]
    m_c = c_o / (area * ul)
    f_r = m_c * (1.0 - torch.exp(-fp / m_c))
    kx = p["hx_effectiveness"] * torch.minimum(c_o, c_ch) / c_o
    g_h = torch.exp(-p["primary_hot_pipe_conductance_w_k"] / c_o)
    g_r = torch.exp(-p["primary_return_pipe_conductance_w_k"] / c_o)
    mu_c = area * f_r * ul / c_o
    f_sys = f_r * kx * g_h / (1.0 - g_h * g_r * (1.0 - mu_c) * (1.0 - kx))
    chi = g_r + c_o * (1.0 - g_h * g_r) / (area * f_r * ul * g_h)
    m_s = p["storage_mass_kg"] * WATER_CP
    f_lt = e_d / (period * d_t * c_l)
    groups = torch.stack([
        f_sys * area * h_abs / e_d,
        chi * ul * d_t * period / h_abs,
        (period / DAY) * m_s * d_t / e_d,
        p["storage_loss_w_k"] * DAY / m_s,
        (p["storage_limit_temp_c"] - p["target_temp_c"]) / d_t,
        c_ch / c_l,
        p["interlayer_conductance_10_w_k"] * DAY / m_s,
        p["charging_pipe_conductance_w_k"] * d_t * period / e_d,
        p["process_pipe_conductance_w_k"] * d_t * period / e_d,
        f_lt,
    ], dim=1)
    norm = torch.stack([
        period * g_abs / h_abs[:, None],
        (t_a - t_ref[:, None]) / d_t[:, None],
        (t_m - t_ref[:, None]) / d_t[:, None],
        g_l,
        (g_abs > 1e-9).to(forcing.dtype),
    ], dim=-1)
    return groups, norm, t_ref, d_t


N_PI = 16


def buckingham(plant: torch.Tensor, forcing: torch.Tensor, dt: float = 3600.0):
    """Generic dimensionless basis (N-Pi). Repeating variables: A_c [L2], m_L [M T-1], c_w [L2 T-2 K-1],
    G_ref = mean absorbed irradiance [M T-3]. Derived scales: time t* = sqrt(m_L / G_ref), temperature
    Theta* = G_ref A_c / (m_L c_w), temperature origin T0 = mean ambient. Every input is made
    dimensionless with these scales only; no group of the model's equations is formed."""
    g_abs, t_a, t_m, g_l = forcing.unbind(-1)
    p = {k: plant[:, i] for k, i in P.items()}
    area, m_l = p["collector_area_m2"], p["load_mass_flow_kg_s"]
    g_ref = g_abs.mean(dim=1)
    t_star = torch.sqrt(m_l / g_ref)
    cap = m_l * WATER_CP
    theta = g_ref * area / cap
    t0 = t_a.mean(dim=1)
    pis = torch.stack([
        p["collector_efficiency_factor"],
        p["ul_w_m2k"] * area / cap,
        p["collector_mass_flow_kg_s"] * p["collector_cp_j_kgk"] / cap,
        p["primary_hot_pipe_conductance_w_k"] / cap,
        p["primary_return_pipe_conductance_w_k"] / cap,
        p["hx_effectiveness"],
        p["storage_loop_mass_flow_kg_s"] / m_l,
        p["storage_mass_kg"] / (m_l * t_star),
        p["storage_loss_w_k"] / cap,
        p["interlayer_conductance_10_w_k"] / cap,
        p["charging_pipe_conductance_w_k"] / cap,
        p["process_pipe_conductance_w_k"] / cap,
        (p["target_temp_c"] - t0) / theta,
        (p["storage_limit_temp_c"] - t0) / theta,
        (forcing.shape[1] * dt) / t_star,
        p["collector_cp_j_kgk"] / WATER_CP,
    ], dim=1)
    norm = torch.stack([
        g_abs / g_ref[:, None],
        (t_a - t0[:, None]) / theta[:, None],
        (t_m - t0[:, None]) / theta[:, None],
        g_l,
        (g_abs > 1e-9).to(forcing.dtype),
    ], dim=-1)
    return pis, norm, t0, theta


N_PI_INV = N_PI - 1


def buckingham_invariant(plant: torch.Tensor, forcing: torch.Tensor, dt: float = 3600.0):
    """N-PiInv: the N-Pi basis with the day as time scale. t* = sqrt(m_L / G_ref) changes with plant size, so
    M_s / (m_L t*) and period / t* do; with t_day the storage ratio is M_s / (m_L t_day) and period / t_day is a
    constant (dropped). Every remaining ratio, the forcing normalization and the decoder scales (T0, Theta*)
    are unchanged when the extensive inputs are multiplied by alpha."""
    pis, norm, t0, theta = buckingham(plant, forcing, dt)
    p = {k: plant[:, i] for k, i in P.items()}
    pis = pis.clone()
    pis[:, 7] = p["storage_mass_kg"] / (p["load_mass_flow_kg_s"] * DAY)
    keep = [j for j in range(N_PI) if j != 14]          # drop period / t*
    return pis[:, keep], norm, t0, theta


N_LEARNED = 10
# Dimension exponents (M, L, T, K) of the N-L inputs: the plant inputs with the two temperatures taken
# relative to the mean mains, then the mean absorbed irradiance. Constants (c_w, the period) drop out on
# centring.
_DIMS = {
    "collector_area_m2": (0, 2, 0, 0), "collector_efficiency_factor": (0, 0, 0, 0),
    "ul_w_m2k": (1, 0, -3, -1), "collector_mass_flow_kg_s": (1, 0, -1, 0),
    "collector_cp_j_kgk": (0, 2, -2, -1), "primary_hot_pipe_conductance_w_k": (1, 2, -3, -1),
    "primary_return_pipe_conductance_w_k": (1, 2, -3, -1), "hx_effectiveness": (0, 0, 0, 0),
    "storage_loop_mass_flow_kg_s": (1, 0, -1, 0), "storage_mass_kg": (1, 0, 0, 0),
    "storage_loss_w_k": (1, 2, -3, -1), "interlayer_conductance_10_w_k": (1, 2, -3, -1),
    "charging_pipe_conductance_w_k": (1, 2, -3, -1), "process_pipe_conductance_w_k": (1, 2, -3, -1),
    "target_temp_c": (0, 0, 0, 1), "storage_limit_temp_c": (0, 0, 0, 1),
    "load_mass_flow_kg_s": (1, 0, -1, 0), "g_ref": (1, 0, -3, 0), "c_water": (0, 2, -2, -1),
}


class LearnedGroups(nn.Module):
    """log pi = A N^T (log x - mean), N an orthonormal basis of the null space of the dimension matrix."""

    def __init__(self, k: int):
        super().__init__()
        dims = torch.tensor(list(_DIMS.values()), dtype=torch.float64).T     # 4 x m
        _u, s, vh = torch.linalg.svd(dims)
        rank = int((s > 1e-9).sum())
        null = vh[rank:].T.float()                                          # m x d
        self.register_buffer("null", null)
        self.register_buffer("center", torch.zeros(null.shape[0]))
        self.coef = nn.Parameter(torch.randn(k, null.shape[1]) * 0.3)

    def log_inputs(self, plant: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        t_m = forcing[..., 2].mean(dim=1)
        x = plant.clone()
        x[:, P["target_temp_c"]] = plant[:, P["target_temp_c"]] - t_m
        x[:, P["storage_limit_temp_c"]] = plant[:, P["storage_limit_temp_c"]] - t_m
        extra = torch.stack([forcing[..., 0].mean(dim=1), torch.full_like(t_m, WATER_CP)], dim=1)
        return torch.log(torch.cat([x, extra], dim=1).clamp_min(1e-12))

    def fit(self, plant: torch.Tensor, forcing: torch.Tensor) -> None:
        self.center.copy_(self.log_inputs(plant, forcing).mean(0))

    def exponents(self) -> torch.Tensor:
        """k x m exponents of the learned groups on the raw inputs (each row dimensionless)."""
        return self.coef @ self.null.T

    def forward(self, plant: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        return (self.log_inputs(plant, forcing) - self.center) @ self.exponents().T


# ---------------------------------------------------------------- N-L2: learned similarity, revised (21 Nov 2026)
N_LEARNED2 = 8
NL2_LR_FACTOR = 0.1        # exponent layer learns 10x slower than the core
NL2_L1 = 1e-3              # sparsity on the exponents (BuckiNet)
EXTENSIVE_NL2 = set(EXTENSIVE) | {"e_d"}
_DIMS2 = {
    **{k: v for k, v in _DIMS.items() if k not in ("g_ref", "c_water")},
    "dT_lim_target": (0, 0, 0, 1),     # T_lim - T_target, so H_T is a monomial
    "g_ref": (1, 0, -3, 0),            # mean absorbed irradiance, W/m2
    "h_abs": (1, 0, -2, 0),            # annual absorbed irradiation, J/m2
    "e_d": (1, 2, -2, 0),              # annual demand, J (an integral of the load history and mains)
    "c_water": (0, 2, -2, -1),
    "period": (0, 0, 1, 0),
}
NL2_KEYS = tuple(_DIMS2)


class LearnedGroups2(nn.Module):
    """N-L2: log pi = E (log x - mean) with every row of E in the null space of [D; s], where D is the
    dimension matrix (M, L, T, K) and s the plant-scaling row (1 for extensive inputs, 0 otherwise), so each
    learned group is dimensionless AND unchanged when the plant is scaled (the model's similarity, which a
    units change alone does not imply). Inputs include the forcing integrals H_abs and E_D, so the model's own
    groups (Phi_gross, B_L, Pi_p, f_L,T, H_T ...) are monomials of them. The learned groups are standardized
    by a non-affine batch norm (a function of invariants stays invariant)."""

    def __init__(self, k: int = N_LEARNED2):
        super().__init__()
        dims = torch.tensor(list(_DIMS2.values()), dtype=torch.float64).T                       # 4 x m
        scale = torch.tensor([[1.0 if key in EXTENSIVE_NL2 else 0.0 for key in NL2_KEYS]], dtype=torch.float64)
        constraint = torch.cat([dims, scale], dim=0)                                             # 5 x m
        _u, sv, vh = torch.linalg.svd(constraint)
        rank = int((sv > 1e-9).sum())
        self.register_buffer("null", vh[rank:].T.float())                                       # m x d
        self.register_buffer("constraint", constraint.float())
        self.register_buffer("center", torch.zeros(len(NL2_KEYS)))
        self.coef = nn.Parameter(torch.randn(k, self.null.shape[1]) * 0.1)
        self.norm = nn.BatchNorm1d(k, affine=False, momentum=0.01)

    def log_inputs(self, plant: torch.Tensor, forcing: torch.Tensor, dt: float = 3600.0) -> torch.Tensor:
        g_abs, _t_a, t_m, g_l = forcing.unbind(-1)
        p = {k: plant[:, i] for k, i in P.items()}
        t_mean = t_m.mean(dim=1)
        e_d = (p["load_mass_flow_kg_s"][:, None] * WATER_CP * g_l
               * torch.clamp(p["target_temp_c"][:, None] - t_m, min=0.0)).sum(dim=1) * dt
        cols = []
        for key in NL2_KEYS:
            if key == "target_temp_c":
                cols.append(p["target_temp_c"] - t_mean)
            elif key == "storage_limit_temp_c":
                cols.append(p["storage_limit_temp_c"] - t_mean)
            elif key == "dT_lim_target":
                cols.append(p["storage_limit_temp_c"] - p["target_temp_c"])
            elif key == "g_ref":
                cols.append(g_abs.mean(dim=1))
            elif key == "h_abs":
                cols.append(g_abs.sum(dim=1) * dt)
            elif key == "e_d":
                cols.append(e_d)
            elif key == "c_water":
                cols.append(torch.full_like(t_mean, WATER_CP))
            elif key == "period":
                cols.append(torch.full_like(t_mean, forcing.shape[1] * dt))
            else:
                cols.append(p[key])
        return torch.log(torch.stack(cols, dim=1).clamp_min(1e-12))

    def fit(self, plant: torch.Tensor, forcing: torch.Tensor) -> None:
        self.center.copy_(self.log_inputs(plant, forcing).mean(0))

    def exponents(self) -> torch.Tensor:
        """k x m exponents of the learned groups on NL2_KEYS (each row dimensionless and scale-invariant)."""
        return self.coef @ self.null.T

    def forward(self, plant: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        return self.norm((self.log_inputs(plant, forcing) - self.center) @ self.exponents().T)

    def l1(self) -> torch.Tensor:
        return self.exponents().abs().sum()


def model_group_exponents() -> dict[str, dict[str, float]]:
    """The model's groups written as monomials of NL2_KEYS (for comparing the learned subspace with them).
    F_sys and chi_p,o are not monomials; Phi and Psi are given in their collector-only (gross) form."""
    return {
        "Phi_gross": {"collector_area_m2": 1, "h_abs": 1, "e_d": -1},
        "Psi_gross": {"ul_w_m2k": 1, "target_temp_c": 1, "period": 1, "h_abs": -1},
        "B_L": {"storage_mass_kg": 1, "c_water": 1, "target_temp_c": 1, "e_d": -1},   # x N_d (a constant)
        "kappa_s": {"storage_loss_w_k": 1, "period": 1, "storage_mass_kg": -1, "c_water": -1},
        "H_T": {"dT_lim_target": 1, "target_temp_c": -1},
        "R_ch": {"storage_loop_mass_flow_kg_s": 1, "load_mass_flow_kg_s": -1},
        "kappa_z": {"interlayer_conductance_10_w_k": 1, "period": 1, "storage_mass_kg": -1, "c_water": -1},
        "Pi_p_ch": {"charging_pipe_conductance_w_k": 1, "target_temp_c": 1, "period": 1, "e_d": -1},
        "Pi_p_L": {"process_pipe_conductance_w_k": 1, "target_temp_c": 1, "period": 1, "e_d": -1},
        "f_L_T": {"e_d": 1, "period": -1, "target_temp_c": -1, "load_mass_flow_kg_s": -1, "c_water": -1},
    }


# ---------------------------------------------------------------- core


class Core(nn.Module):
    """Static MLP -> FiLM on the per-step input projection and initial GRU state -> heads."""

    def __init__(self, n_static: int, n_dynamic: int, n_zeta: int, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.static = nn.Sequential(nn.Linear(n_static, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.film = nn.Linear(hidden, 2 * hidden)
        self.h0 = nn.Linear(hidden, layers * hidden)
        self.inp = nn.Linear(n_dynamic, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1 + n_zeta))
        self.layers, self.hidden = layers, hidden

    def forward(self, static: torch.Tensor, dynamic: torch.Tensor, h: torch.Tensor | None = None):
        """Outputs for a stretch of steps and the final GRU state (h None: start of the year)."""
        s = self.static(static)
        gamma, beta = self.film(s).chunk(2, dim=-1)
        x = torch.tanh(self.inp(dynamic)) * (1.0 + gamma[:, None]) + beta[:, None]
        if h is None:
            h = torch.tanh(self.h0(s)).view(-1, self.layers, self.hidden).transpose(0, 1).contiguous()
        y, h = self.gru(x, h)
        return self.head(torch.cat([y, s[:, None].expand(-1, y.shape[1], -1)], dim=-1)), h


class Standardizer(nn.Module):
    """Fixed affine standardization fitted on the training set (buffers, saved with the model)."""

    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))

    def fit(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).double()
        self.mean.copy_(flat.mean(0).float())
        self.std.copy_(flat.std(0).clamp_min(1e-6).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


KINDS = ("ND", "NS", "NSphys", "NPi", "NL", "NL2", "NDsfd", "NSdd", "NPiInv")


class Surrogate(nn.Module):
    def __init__(self, kind: str, n_zeta: int = 20, hidden: int = 128, layers: int = 2):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.n_zeta = n_zeta
        n_static = {"ND": len(PLANT_KEYS), "NDsfd": len(PLANT_KEYS), "NPi": N_PI, "NPiInv": N_PI_INV,
                    "NL": N_LEARNED, "NL2": N_LEARNED2}.get(kind, len(GROUP_KEYS))
        n_dyn = 5
        if kind == "NL":
            self.learned = LearnedGroups(N_LEARNED)
        if kind == "NL2":
            self.learned = LearnedGroups2(N_LEARNED2)
        self.s_static = Standardizer(n_static)
        self.s_dyn = Standardizer(n_dyn)
        self.core = Core(n_static, n_dyn, n_zeta, hidden, layers)

    # inputs the core sees -------------------------------------------------
    def features(self, plant: torch.Tensor, forcing: torch.Tensor):
        if self.kind == "ND":
            static = torch.where(LOG_MASK.to(plant.device), torch.log(plant.clamp_min(1e-12)), plant)
            g_abs, t_a, t_m, g_l = forcing.unbind(-1)
            dyn = torch.stack([g_abs, t_a, t_m, g_l, (g_abs > 1e-9).to(forcing.dtype)], dim=-1)
            return static, dyn, None
        if self.kind == "NDsfd":
            static = torch.where(LOG_MASK.to(plant.device), torch.log(plant.clamp_min(1e-12)), plant)
            _groups, norm, t_ref, d_t = encode(plant, forcing)
            return static, norm, (t_ref, d_t)
        if self.kind == "NPi":
            pis, norm, t0, theta = buckingham(plant, forcing)
            return torch.log(pis.clamp_min(1e-12)), norm, (t0, theta)
        if self.kind == "NPiInv":
            pis, norm, t0, theta = buckingham_invariant(plant, forcing)
            return torch.log(pis.clamp_min(1e-12)), norm, (t0, theta)
        if self.kind in ("NL", "NL2"):
            _pis, norm, t0, theta = buckingham(plant, forcing)
            return self.learned(plant, forcing), norm, (t0, theta)
        groups, norm, t_ref, d_t = encode(plant, forcing)
        return torch.log(groups.clamp_min(1e-12)), norm, (t_ref, d_t)

    def fit_standardizers(self, plant: torch.Tensor, forcing: torch.Tensor) -> None:
        if self.kind in ("NL", "NL2"):
            # centre the log inputs once; the learned groups then need no standardization (it would go stale)
            self.learned.fit(plant, forcing)
            _s, dyn, _ = self.features(plant, forcing)
            self.s_dyn.fit(dyn)
            return
        static, dyn, _ = self.features(plant, forcing)
        self.s_static.fit(static)
        self.s_dyn.fit(dyn)

    def param_groups(self, lr: float) -> list[dict]:
        """Optimizer groups: N-L2's exponent layer at a reduced learning rate, everything else at lr."""
        if self.kind != "NL2":
            return [{"params": list(self.parameters()), "lr": lr}]
        slow = [self.learned.coef]
        rest = [prm for prm in self.parameters() if prm is not self.learned.coef]
        return [{"params": rest, "lr": lr}, {"params": slow, "lr": lr * NL2_LR_FACTOR}]

    def regularization(self) -> torch.Tensor | None:
        """Extra loss term (N-L2: L1 on the learned exponents), None for the other rungs."""
        return NL2_L1 * self.learned.l1() if self.kind == "NL2" else None

    def prepare(self, plant: torch.Tensor, forcing: torch.Tensor):
        """Standardized core inputs of the whole year (the encoder needs the full-year integrals)."""
        static, dyn, scales = self.features(plant, forcing)
        return self.s_static(static), self.s_dyn(dyn), scales

    def run(self, prepared, plant: torch.Tensor, forcing: torch.Tensor, start: int, stop: int, h=None):
        """Predictions for steps [start, stop) continuing from GRU state h; returns (T_del, profile, h)."""
        static, dyn, scales = prepared
        out, h = self.core(static, dyn[:, start:stop], h)
        t_del, profile = self.decode(out, plant, forcing[:, start:stop], scales)
        return t_del, profile, h

    def forward(self, plant: torch.Tensor, forcing: torch.Tensor, chunk: int = 2190):
        prepared = self.prepare(plant, forcing)
        h, parts_t, parts_p = None, [], []
        for start in range(0, forcing.shape[1], chunk):
            t, p, h = self.run(prepared, plant, forcing, start, start + chunk, h)
            parts_t.append(t)
            parts_p.append(p)
        return torch.cat(parts_t, 1), torch.cat(parts_p, 1)

    def decode(self, out: torch.Tensor, plant: torch.Tensor, forcing: torch.Tensor, scales):
        z, prof = out[..., 0], out[..., 1:]
        t_m = forcing[..., 2]
        t_target = plant[:, P["target_temp_c"]][:, None]
        t_del = t_m + (t_target - t_m).clamp_min(0.0) * torch.sigmoid(z)
        if self.kind in ("ND", "NSdd"):
            profile = 60.0 + 25.0 * prof
        else:
            t_ref, d_t = scales
            if self.kind == "NSphys":
                # theta(zeta) non-increasing from the top: top value minus cumulative softplus steps
                top = prof[..., :1]
                steps = nn.functional.softplus(prof[..., 1:]) * 0.1
                prof = torch.cat([top, top - torch.cumsum(steps, dim=-1)], dim=-1)
            profile = t_ref[:, None, None] + d_t[:, None, None] * prof
        return t_del, profile


def scale_plants(plant: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    """Matched-plant transformation: extensive inputs times alpha (groups and normalized forcing unchanged)."""
    factor = torch.where(EXTENSIVE_MASK.to(plant.device), torch.exp(log_alpha)[:, None], torch.ones_like(plant))
    return plant * factor


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["Surrogate", "encode", "scale_plants", "PLANT_KEYS", "GROUP_KEYS", "EXTENSIVE", "math"]
