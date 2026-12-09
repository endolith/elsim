"""Tests for the brute-force best-response machinery used in experiments/ann.

These live in the repo's pytest suite (not as asserts in a script) so that they
run with `pytest` and with the project's doctest configuration.
"""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from experiments.ann.run_population import expected_utility_matrix
from experiments.ann.voters import ballot_grid


@settings(max_examples=25, deadline=None)
@given(u=arrays(float, (3, 5), elements=st.floats(0, 1)),
       seed=st.integers(0, 10_000))
def test_returned_ballot_is_argmax(u, seed):
    """The chosen ballot maximises expected utility over the whole ballot grid."""
    rng = np.random.default_rng(seed)
    grid = ballot_grid(5, kind="approval")
    prof = grid[rng.integers(0, len(grid), size=(200, 3))]
    util = expected_utility_matrix(u, prof, grid)
    best = util.max(1)
    assert np.all(util[np.arange(len(u)), util.argmax(1)] >= best - 1e-12)


def test_unsigned_ballots_wrap_when_subtracted():
    """Regression: uint8 arithmetic wrapped, making low scores look 'honest'.

    np.uint8(0) - np.uint8(5) == 251, so a tie-break written as
    np.abs(grid - honest).sum(1) preferred the all-zero ballot.  The grid is now
    int64 and any distance must be computed in a signed dtype.
    """
    honest = np.array([5, 3, 0, 4, 1], dtype=np.uint8)
    zero = np.zeros(5, dtype=np.uint8)
    assert int(np.abs(zero - honest)[0]) == 251            # the bug, demonstrated
    assert np.abs(zero - honest).sum() > 500               # unsigned "distance"
    assert np.abs(zero.astype(int) - honest.astype(int)).sum() == 13   # true distance
    assert ballot_grid(5, kind="score").dtype == np.int64  # the fix


def test_ballots_are_signed_integers():
    for kind in ("approval", "score"):
        assert np.issubdtype(ballot_grid(4, kind=kind).dtype, np.signedinteger)


@pytest.mark.parametrize("kind", ["approval", "score"])
def test_every_grid_row_is_distinct(kind):
    g = ballot_grid(4, max_score=3, kind=kind)
    assert len({tuple(r) for r in g}) == len(g)
    assert len(g) == (2 ** 4 if kind == "approval" else 4 ** 4)


def test_approving_favourite_dominates_abstaining():
    """Approval dominance: approving your favourite is never worse than abstaining."""
    rng = np.random.default_rng(0)
    grid = ballot_grid(5, kind="approval")
    u = rng.random((20, 5))
    prof = grid[rng.integers(0, len(grid), size=(500, 8))]
    util = expected_utility_matrix(u, prof, grid)
    zero = np.flatnonzero((grid == 0).all(1))[0]
    fav = [np.flatnonzero((grid == np.eye(5, dtype=int)[v.argmax()]).all(1))[0] for v in u]
    assert np.all(np.array([util[i, fav[i]] - util[i, zero] for i in range(len(u))]) >= -1e-12)
