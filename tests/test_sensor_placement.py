import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from sensor_placement import A, gramian, perturbed_models, rank_pairs, score  # noqa: E402


def test_gramian_matches_numerical_integration():
    C = np.eye(4)[[1, 2]]
    numeric, _ = quad_vec(lambda t: expm(A * t).T @ C.T @ C @ expm(A * t), 0, 1800, epsrel=1e-10)
    np.testing.assert_allclose(gramian((1, 2), 30), numeric, rtol=1e-8)


def test_scores_match_the_report():
    np.testing.assert_allclose(score((1, 2), 30), 14.8430, atol=5e-3)
    np.testing.assert_allclose(score((0, 3), 30), 8.2076, atol=5e-3)


def test_middle_pair_wins_nominally_and_under_perturbation():
    assert rank_pairs(30)[0][0] == (1, 2)
    assert all(rank_pairs(30, model)[0][0] == (1, 2) for model in perturbed_models())
