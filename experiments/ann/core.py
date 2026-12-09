"""
Core primitives for the voter-side experiments.

Everything here is small, deterministic given an rng, and defined by contract:

    ballot_grid        every legal ballot, in a canonical order
    expected_utility   (V, C) utilities x (D, K, C) opponent profiles -> (V, B)
    best_ballot        argmax over the row, ties broken uniformly at random

The bug history that shaped this module: unsigned ballot dtypes wrapped when
subtracted (breaking tie-breaks), epsilon noise inside "zero uncertainty"
beliefs created fake strict preferences, and strategies were averaged across
different voters.  Hence: ballots are signed integers, no fiddling with
near-ties, and no operation that mixes across voters.

>>> import numpy as np
>>> g = ballot_grid(2, kind="approval")
>>> g.tolist()
[[0, 0], [0, 1], [1, 0], [1, 1]]
>>> u = np.array([[1.0, 0.0]])
>>> opp = np.zeros((1, 1, 2), dtype=int)        # one opponent approving nobody
>>> expected_utility(u, opp, g).round(2)
array([[1., 0., 1., 1.]])
>>> int(best_ballot(np.array([0.5, 1.0, 0.2]), np.random.default_rng(0)))
1
"""
from __future__ import annotations

import numpy as np

__all__ = ["ballot_grid", "honest_ballots", "expected_utility", "best_ballot",
           "best_response"]


def ballot_grid(n_cands, max_score=5, kind="score"):
    """Every legal ballot, shape (B, n_cands), dtype int64.

    Approval: 2**C ballots.  Score 0..max_score: (max_score+1)**C ballots.

    >>> ballot_grid(3, kind="approval").shape
    (8, 3)
    >>> ballot_grid(2, max_score=2).tolist()
    [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1], [2, 2]]
    """
    if kind == "approval":
        levels = np.arange(2)
    elif kind == "score":
        levels = np.arange(max_score + 1)
    else:
        raise ValueError(f"unknown ballot kind {kind!r}")
    grids = np.meshgrid(*([levels] * n_cands), indexing="ij")
    return np.stack(grids, -1).reshape(-1, n_cands).astype(np.int64)


def honest_ballots(utilities, kind="score", max_score=5):
    """Sincere ballots: normalised utilities for score, above-mean for approval.

    Note that approval has no sincere ballot in principle; `> mean` is Merrill's
    rule of thumb and is what elsim.strategies.approval_optimal implements.
    """
    from elsim.strategies import approval_optimal, honest_normed_scores
    if kind == "approval":
        return approval_optimal(utilities).astype(np.int64)
    return np.rint(honest_normed_scores(utilities, max_score=max_score)).astype(np.int64)


def expected_utility(utilities, opponents, grid, chunk=64):
    """Expected utility of each ballot for each voter.

    utilities  (V, C)      : each voter's utilities
    opponents  (D, K, C)   : D hypothetical election profiles of K opponents
    grid       (B, C)      : legal ballots
    returns    (V, B)      : E[u(winner)] for every voter and ballot

    >>> import numpy as np
    >>> g = ballot_grid(2, kind="approval")
    >>> opp = np.array([[[0, 1]]])                  # the opponent approves 1
    >>> expected_utility(np.array([[1.0, 0.0]]), opp, g).round(2)
    array([[0., 0., 1., 0.]])

    Approving candidate 1 loses to the opponent's vote for 1; approving the
    favourite forces at least a tie, which the voter wins.  This asymmetry is
    the whole subject matter of the experiments.
    """
    utilities = np.atleast_2d(np.asarray(utilities, dtype=float))
    opponents = np.asarray(opponents)
    totals = opponents.sum(1)                                    # (D, C)
    winners = (totals[:, None, :] + grid[None, :, :]).argmax(2)  # (D, B)
    out = np.empty((len(utilities), grid.shape[0]))
    for i in range(0, len(utilities), chunk):
        out[i:i + chunk] = utilities[i:i + chunk][:, winners].mean(1)
    return out


def best_ballot(expected, rng):
    """Index of a best ballot in a (B,) expected-utility row.

    Ties are broken uniformly at random, never by a behavioural rule.

    >>> import numpy as np
    >>> best_ballot(np.array([0.1, 0.9, 0.1]), np.random.default_rng(0))
    1
    """
    best = np.flatnonzero(expected >= expected.max() - 1e-12)
    return int(best[rng.integers(best.size)])


def best_response(utilities, opponents, grid, rng):
    """(V,) indices of each voter's best ballot against the same profiles."""
    util = expected_utility(utilities, opponents, grid)
    return np.array([best_ballot(row, rng) for row in util])


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())
