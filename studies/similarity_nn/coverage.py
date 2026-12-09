"""Group-space coverage reference used everywhere in the paper (Figs. 3 and 7, the scan, the supplement tables).

The network trained on N plants takes the first N rows of one fixed permutation (SUBSET_SEED) of the
item_id-sorted training set and splits them as train.py does: the first n_val = max(4, N // 10) rows validate,
the remaining n_fit rows are fitted. A design's coverage distance is its nearest-neighbour distance to the fit
plants in log10 group space, each group divided by its spread over the whole training set. The threshold tau_90
is the 90 % quantile of the validation plants' distances to the fit plants, so no test plant enters it. A design
is covered when d_NN / tau_90 <= 1.

Only numpy and scipy, so a GPU-only timing environment can import it.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

SUBSET_SEED = 12345        # train.SUBSET_SEED
COVER_Q = 0.9


def split(n_total: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(fit, val) row indices of the N-plant network, as in train.py (N >= 40)."""
    sub = np.random.default_rng(SUBSET_SEED).permutation(n_total)[:n]
    n_val = max(4, n // 10)
    return sub[n_val:], sub[:n_val]


def reference(log_groups: np.ndarray, n: int, scale: np.ndarray | None = None) -> tuple[cKDTree, float, np.ndarray, int, int]:
    """Fit-pool tree, tau_90 from the validation split, the scale, n_fit and n_val for the N-plant network.

    log_groups: log10 groups of the item_id-sorted training set (rows, groups)."""
    if scale is None:
        scale = log_groups.std(axis=0)
    fit, val = split(len(log_groups), n)
    tree = cKDTree(log_groups[fit] / scale)
    tau = float(np.quantile(tree.query(log_groups[val] / scale)[0], COVER_Q))
    return tree, tau, scale, len(fit), len(val)
