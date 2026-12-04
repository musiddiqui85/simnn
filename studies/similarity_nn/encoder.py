"""Fixed similarity encoder and decoder (plan Section 3.3), NumPy reference implementation.

The common interface of every network is dimensional:

* plant: the PLANT_KEYS below (SI units, temperatures in deg C);
* forcing per integration step: absorbed irradiance G_abs (W/m2), ambient T_a (C), mains T_m (C),
  load-flow fraction g_L in [0, 1], step length dt (s).

The encoder maps them to the groups the model sees and to the normalized forcing; the decoder maps a
normalized temperature back, T = T_ref + Delta_T_L theta. T_ref is the period-mean mains temperature.
The PyTorch version in models.py reproduces this NumPy reference to round-off.
"""
from __future__ import annotations

import numpy as np

WATER_CP = 4180.0
NOMINAL_KAPPA_NODES = 10
PLANT_KEYS = (
    "collector_area_m2",
    "collector_efficiency_factor",       # F'
    "ul_w_m2k",
    "collector_mass_flow_kg_s",
    "collector_cp_j_kgk",
    "primary_hot_pipe_conductance_w_k",
    "primary_return_pipe_conductance_w_k",
    "hx_effectiveness",
    "storage_loop_mass_flow_kg_s",
    "storage_mass_kg",
    "storage_loss_w_k",
    "interlayer_conductance_10_w_k",     # interface conductance at 10 layers (continuum property)
    "charging_pipe_conductance_w_k",
    "process_pipe_conductance_w_k",
    "target_temp_c",
    "storage_limit_temp_c",
    "load_mass_flow_kg_s",               # nominal (peak) load flow, g_L = 1
)
GROUP_KEYS = (
    "Phi_sys", "Psi_sys", "B_L", "kappa_s", "HT", "R_ch", "kappa_z_10", "Pi_p_ch", "Pi_p_L", "f_L_T",
)
"""The groups the dimensionless core sees (N_d = 365 is fixed by the annual period)."""
LOW_SOLAR_THRESHOLD = 1.0e-9


def primary_loop(plant: dict) -> dict:
    """F_sys and chi_p_o from the primary-loop component equations."""
    c_o = plant["collector_mass_flow_kg_s"] * plant["collector_cp_j_kgk"]
    c_ch = plant["storage_loop_mass_flow_kg_s"] * WATER_CP
    area, ul, fp = plant["collector_area_m2"], plant["ul_w_m2k"], plant["collector_efficiency_factor"]
    m_c = c_o / (area * ul)
    f_r = m_c * (1.0 - np.exp(-fp / m_c))
    kx = plant["hx_effectiveness"] * np.minimum(c_o, c_ch) / c_o
    g_h = np.exp(-plant["primary_hot_pipe_conductance_w_k"] / c_o)
    g_r = np.exp(-plant["primary_return_pipe_conductance_w_k"] / c_o)
    mu_c = area * f_r * ul / c_o
    f_sys = f_r * kx * g_h / (1.0 - g_h * g_r * (1.0 - mu_c) * (1.0 - kx))
    chi = g_r + c_o * (1.0 - g_h * g_r) / (area * f_r * ul * g_h)
    return {"F_sys": f_sys, "chi_p_o": chi, "C_ch": c_ch}


def encode(plant: dict, g_abs: np.ndarray, t_amb: np.ndarray, t_mains: np.ndarray, g_load: np.ndarray,
           dt: np.ndarray) -> tuple[dict, dict, dict]:
    """(groups, normalized forcing, scales) of one plant-year.

    Normalized forcing per step: s (= P G_abs / H_abs), theta_a, theta_m, r_L (= g_L / f_L,T),
    g_ch (charging availability), dtau.
    """
    period = float(np.sum(dt))
    t_ref = float(np.mean(t_mains))      # equal steps: period mean
    d_t = float(plant["target_temp_c"]) - t_ref
    c_l = float(plant["load_mass_flow_kg_s"]) * WATER_CP
    h_abs = float(np.sum(g_abs * dt))
    e_d = float(np.sum(c_l * g_load * np.maximum(plant["target_temp_c"] - t_mains, 0.0) * dt))
    loop = primary_loop(plant)
    day = 86400.0
    n_d = period / day
    m_s = float(plant["storage_mass_kg"]) * WATER_CP
    f_lt = e_d / (period * d_t * c_l)
    groups = {
        "Phi_sys": loop["F_sys"] * plant["collector_area_m2"] * h_abs / e_d,
        "Psi_sys": loop["chi_p_o"] * plant["ul_w_m2k"] * d_t * period / h_abs,
        "B_L": n_d * m_s * d_t / e_d,
        "kappa_s": plant["storage_loss_w_k"] * day / m_s,
        "HT": (plant["storage_limit_temp_c"] - plant["target_temp_c"]) / d_t,
        "R_ch": loop["C_ch"] / c_l,
        "kappa_z_10": plant["interlayer_conductance_10_w_k"] * day / m_s,
        "Pi_p_ch": plant["charging_pipe_conductance_w_k"] * d_t * period / e_d,
        "Pi_p_L": plant["process_pipe_conductance_w_k"] * d_t * period / e_d,
        "f_L_T": f_lt,
    }
    forcing = {
        "s_tau": period * g_abs / h_abs,
        "theta_a": (t_amb - t_ref) / d_t,
        "theta_m": (t_mains - t_ref) / d_t,
        "r_L_tau": g_load / f_lt,
        "g_ch_tau": (g_abs > LOW_SOLAR_THRESHOLD).astype(float),
        "dtau": dt / period,
    }
    scales = {"T_ref": t_ref, "Delta_T_L": d_t, "E_D": e_d, "H_abs": h_abs, "period": period, "N_d": n_d}
    return groups, forcing, scales


def decode(theta: np.ndarray, scales: dict) -> np.ndarray:
    return scales["T_ref"] + scales["Delta_T_L"] * np.asarray(theta)
