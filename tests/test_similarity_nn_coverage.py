"""Coverage reference of the similarity-informed study: same fit/validation split as train.py, no test plants."""
from __future__ import annotations

import numpy as np
import pytest

from studies.similarity_nn import coverage


@pytest.mark.parametrize("n", [64, 256, 1024, 4096, 16384])
def test_split_matches_train(n: int) -> None:
    total = 16384
    perm = np.random.default_rng(12345).permutation(total)     # train.SUBSET_SEED
    n_val = max(4, n // 10)
    fit, val = coverage.split(total, n)
    assert np.array_equal(val, perm[:n][:n_val])
    assert np.array_equal(fit, perm[:n][n_val:])


def test_tau_is_validation_quantile() -> None:
    rng = np.random.default_rng(0)
    groups = rng.normal(size=(2000, 10))
    tree, tau, scale, n_fit, n_val = coverage.reference(groups, 1024)
    fit, val = coverage.split(len(groups), 1024)
    assert (n_fit, n_val) == (len(fit), len(val)) == (922, 102)
    d_val = tree.query(groups[val] / scale)[0]
    assert tau == pytest.approx(np.quantile(d_val, 0.9))
    assert np.mean(d_val <= tau) == pytest.approx(0.9, abs=0.01)
    assert tree.query(groups[fit] / scale)[0].max() == 0.0      # fit plants are the tree
