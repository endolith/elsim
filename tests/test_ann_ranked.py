"""Vectorised ranked rules must agree with elsim.methods election by election.

elsim returns None when an election is tied; the vectorised versions return a
boolean mask of co-winners.  Agreement therefore means: on decided elections the
single winner matches, and on tied elections the mask has more than one member.
"""
import numpy as np
import pytest

from elsim.methods import borda, fptp, irv
from experiments.ann.ranked import (borda_mask, irv_mask, make_rankings,
                                    plurality_mask, rankings)

CASES = [("plurality", plurality_mask, fptp),
         ("borda", borda_mask, borda),
         ("irv", irv_mask, irv)]


@pytest.mark.parametrize("name,mine,theirs", CASES)
def test_matches_elsim(name, mine, theirs):
    g = make_rankings(5)
    rng = np.random.default_rng(0)
    ballots = np.array([g[rng.permutation(len(g))[:9]] for _ in range(200)])
    mask = mine(ballots)
    for i, election in enumerate(ballots):
        ref = theirs(election)
        winners = np.flatnonzero(mask[i])
        if ref is None:
            assert len(winners) > 1, f"{name}: elsim tied, mask has one winner"
        else:
            assert list(winners) == [ref], f"{name}: {winners} != {ref}"


def test_ranking_grid_is_complete():
    g = make_rankings(5)
    assert len(g) == 120
    assert all(sorted(row) == list(range(5)) for row in g)


def test_honest_ranking_sorts_by_utility():
    u = np.array([[0.1, 0.9, 0.4]])
    assert rankings(u).tolist() == [[1, 2, 0]]
