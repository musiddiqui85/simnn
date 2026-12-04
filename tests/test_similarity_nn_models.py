"""Network rungs of the similarity-informed study: shapes and exact scale invariance of the invariant rungs."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import qmc

torch = pytest.importorskip("torch")

from studies.similarity_nn.models import KINDS, PLANT_KEYS, WATER_CP, Surrogate, scale_plants  # noqa: E402

INVARIANT = ("NS", "NSphys", "NSdd", "NPiInv")
NOT_INVARIANT = ("ND", "NDsfd", "NPi")

_ENVELOPE = {
    "collector_area_m2": (20.0, 5000.0, True),
    "collector_efficiency_factor": (0.85, 0.97, False),
    "ul_w_m2k": (0.8, 4.5, True),
    "collector_flow_kg_s_m2": (0.005, 0.03, True),
    "collector_cp_j_kgk": (1800.0, 2500.0, False),
    "primary_hot_ua_w_km2": (0.005, 0.1, True),
    "primary_return_ua_w_km2": (0.005, 0.1, True),
    "hx_effectiveness": (0.5, 0.9, False),
    "charging_flow_kg_s_m2": (0.004, 0.04, True),
    "storage_l_m2": (20.0, 300.0, True),
    "tank_u_w_m2k": (0.3, 1.5, True),
    "vertical_k_w_mk": (0.6, 5.0, True),
    "charging_pipe_ua_w_km2": (0.005, 0.1, True),
    "process_pipe_ua_w_km2": (0.005, 0.1, True),
    "target_temp_c": (50.0, 90.0, False),
    "storage_limit_temp_c": (95.0, 99.0, False),
    "daily_demand_kwh_m2": (1.5, 40.0, True),
}


def _sample_plants(n: int, seed: int = 11, mean_load: float = 0.4, mean_mains_c: float = 20.0) -> list[dict]:
    keys = tuple(_ENVELOPE)
    m = int(np.ceil(np.log2(max(n, 2))))
    unit = qmc.Sobol(d=len(keys), scramble=True, seed=seed).random_base2(m)[:n]
    plants = []
    for i in range(n):
        row = {}
        for j, k in enumerate(keys):
            lo, hi, log = _ENVELOPE[k]
            u = float(unit[i, j])
            row[k] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))) if log else lo + u * (hi - lo)
        area = row["collector_area_m2"]
        volume = area * row["storage_l_m2"] / 1000.0
        diameter = (2.0 * volume / np.pi) ** (1.0 / 3.0)
        height = 2.0 * diameter
        tank_area = 2.5 * np.pi * diameter ** 2
        cross = np.pi * diameter ** 2 / 4.0
        d_t = row["target_temp_c"] - mean_mains_c
        m_load = (row["daily_demand_kwh_m2"] * 3.6e6 * area) / (WATER_CP * d_t * 86400.0 * mean_load)
        plants.append({
            "collector_area_m2": area,
            "collector_efficiency_factor": row["collector_efficiency_factor"],
            "ul_w_m2k": row["ul_w_m2k"],
            "collector_mass_flow_kg_s": row["collector_flow_kg_s_m2"] * area,
            "collector_cp_j_kgk": row["collector_cp_j_kgk"],
            "primary_hot_pipe_conductance_w_k": row["primary_hot_ua_w_km2"] * area,
            "primary_return_pipe_conductance_w_k": row["primary_return_ua_w_km2"] * area,
            "hx_effectiveness": row["hx_effectiveness"],
            "storage_loop_mass_flow_kg_s": row["charging_flow_kg_s_m2"] * area,
            "storage_mass_kg": 1000.0 * volume,
            "storage_loss_w_k": row["tank_u_w_m2k"] * tank_area,
            "interlayer_conductance_10_w_k": row["vertical_k_w_mk"] * cross / (height / 10.0),
            "charging_pipe_conductance_w_k": row["charging_pipe_ua_w_km2"] * area,
            "process_pipe_conductance_w_k": row["process_pipe_ua_w_km2"] * area,
            "target_temp_c": row["target_temp_c"],
            "storage_limit_temp_c": row["storage_limit_temp_c"],
            "load_mass_flow_kg_s": float(m_load),
        })
    return plants


def _inputs(n: int = 8, hours: int = 96):
    rng = np.random.default_rng(3)
    plants = _sample_plants(n)
    plant = torch.tensor([[p[k] for k in PLANT_KEYS] for p in plants], dtype=torch.float32)
    hour = np.arange(hours) % 24
    g_abs = np.clip(800 * np.sin(np.pi * (hour - 6) / 12), 0, None)[None] * rng.uniform(0.6, 1.0, (n, 1))
    t_a = 20 + 8 * np.sin(2 * np.pi * hour / 24)[None] + rng.normal(0, 1, (n, hours))
    t_m = np.full((n, hours), 18.0) + rng.uniform(0, 4, (n, 1))
    g_l = ((hour >= 8) & (hour < 18)).astype(float)[None] * rng.uniform(0.5, 1.0, (n, hours))
    forcing = torch.tensor(np.stack([g_abs, t_a, t_m, g_l], axis=-1), dtype=torch.float32)
    return plant, forcing


@pytest.mark.parametrize("kind", KINDS)
def test_every_rung_runs_with_the_dimensional_interface(kind: str) -> None:
    plant, forcing = _inputs()
    torch.manual_seed(0)
    model = Surrogate(kind, hidden=16)
    model.fit_standardizers(plant, forcing)
    t_del, profile = model(plant, forcing, chunk=40)
    assert t_del.shape == forcing.shape[:2]
    assert profile.shape == forcing.shape[:2] + (20,)
    assert torch.isfinite(t_del).all() and torch.isfinite(profile).all()


@pytest.mark.parametrize("kind", INVARIANT + NOT_INVARIANT)
def test_scale_invariance_only_where_built_in(kind: str) -> None:
    plant, forcing = _inputs()
    torch.manual_seed(0)
    model = Surrogate(kind, hidden=16).double()
    plant, forcing = plant.double(), forcing.double()
    model.fit_standardizers(plant, forcing)
    model.eval()
    with torch.no_grad():
        base_t, base_p = model(plant, forcing)
        gaps = []
        for alpha in (0.02, 80.0):
            log_a = torch.full((len(plant),), math.log(alpha), dtype=torch.float64)
            t, p = model(scale_plants(plant, log_a), forcing)
            gaps.append(max(float((t - base_t).abs().max()), float((p - base_p).abs().max())))
    if kind in INVARIANT:
        assert max(gaps) < 1e-8
    else:
        assert max(gaps) > 1e-3
