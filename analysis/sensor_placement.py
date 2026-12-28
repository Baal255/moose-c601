"""Sensor placement for a four-zone room, scored with the observability Gramian.

The room is a chain of four thermal zones, S1 to S4. Temperature differences follow
ds/dt = A s. For a set of sensors with output matrix C, the finite-horizon Gramian

    W(h) = integral from 0 to h of exp(A' t) C' C exp(A t) dt

measures how much of the initial disturbance reaches the sensors. Its smallest eigenvalue is
the score of the disturbance that is hardest to see, so the best pair is the one with the
largest smallest eigenvalue.

Nominal model: the early 13 x 6 x 3 m room. The numbers rank positions inside this model.
They are not an estimator covariance.
"""
from itertools import combinations, product

import numpy as np

ZONES = ("S1", "S2", "S3", "S4")
# 1/s. Off-diagonal: exchange with the neighbouring zone. Row sums: loss to the surroundings.
A = 1e-4 * np.array([
    [-3.943, 2.806, 0.0, 0.0],
    [2.806, -6.228, 2.806, 0.0],
    [0.0, 2.806, -6.228, 2.806],
    [0.0, 0.0, 2.806, -3.943],
])


def gramian(sensors, minutes, dynamics=A):
    """Finite-horizon Gramian in seconds, from the eigenbasis of a symmetric A."""
    rates, basis = np.linalg.eigh(dynamics)
    sums = rates[:, None] + rates
    integrals = np.expm1(60 * minutes * sums) / sums
    rows = basis[list(sensors)]
    return basis @ ((rows.T @ rows) * integrals) @ basis.T


def score(sensors, minutes=30, dynamics=A):
    return float(np.linalg.eigvalsh(gramian(sensors, minutes, dynamics))[0])


def rank_pairs(minutes=30, dynamics=A):
    """All six sensor pairs, best first."""
    scores = {pair: score(pair, minutes, dynamics) for pair in combinations(range(4), 2)}
    return sorted(scores.items(), key=lambda item: -item[1])


def perturbed_models(spread=0.2):
    """The 128 corner cases: 3 couplings and 4 losses, each moved by +/- spread."""
    incidence = np.eye(4)[:, :-1] - np.eye(4)[:, 1:]
    coupling = A[range(3), range(1, 4)]
    loss = -A.sum(axis=1)
    for f in product((1 - spread, 1 + spread), repeat=7):
        yield -(incidence * (coupling * f[:3])) @ incidence.T - np.diag(loss * f[3:])


def main():
    for minutes in (5, 30, 120):
        print(f"Horizon {minutes} min")
        for pair, value in rank_pairs(minutes):
            print(f"  {ZONES[pair[0]]}-{ZONES[pair[1]]}  {value:10.4f} s")
    wins = sum(rank_pairs(30, model)[0][0] == (1, 2) for model in perturbed_models())
    print(f"S2-S3 stays the best pair in {wins} of 128 perturbed models (30 min)")


if __name__ == "__main__":
    main()
