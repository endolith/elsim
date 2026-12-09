"""
Ranked ballots: plurality, Borda and IRV, with vectorised winner *sets*.

Two design notes:

* `elsim.methods` scores one election at a time and returns `None` when the result
  is tied, which is too slow and too coarse here: a voter evaluating all C!
  ballots against many hypothetical profiles needs the tie handled, and ties are
  common at V = 9.
* Ties are therefore represented as a boolean mask of co-winners.  A voter's
  expected utility averages over the co-winners (equivalent to uniform random
  tie-breaking in expectation); an actual election outcome samples one winner
  uniformly from the mask.  No systematic bias toward index 0.

`tests/test_ann_ranked.py` checks these against `elsim.methods` on every
unambiguous election and checks that ties correspond to elsim's `None`.
"""
from __future__ import annotations

import itertools

import numpy as np

__all__ = ["make_rankings", "rankings", "plurality_mask", "borda_mask",
           "irv_mask", "MASK_RULES", "play_noinfo", "sample_winners"]


def make_rankings(n_cands):
    """All C! rankings, shape (C!, C); position 0 is the first preference."""
    return np.array(list(itertools.permutations(range(n_cands))), dtype=np.int64)


def rankings(utilities):
    """Honest rankings: candidates ordered by decreasing utility."""
    return np.argsort(-np.asarray(utilities), axis=-1, kind="stable")


def _batch(ballots):
    b = np.asarray(ballots)
    if b.ndim == 2:
        b = b[None, ...]
    return b, b.shape[0], b.shape[1], b.shape[2]


def _mask_from_scores(scores):
    return scores == scores.max(1, keepdims=True)


def _onehot(cands, C):
    """(..., C) boolean: one True per entry, at the stated candidate."""
    return cands[..., None] == np.arange(C)


def plurality_mask(ballots):
    b, E, V, C = _batch(ballots)
    return _mask_from_scores(_onehot(b[:, :, 0], C).sum(1).astype(np.int64))


def borda_mask(ballots):
    b, E, V, C = _batch(ballots)
    scores = np.zeros((E, C), dtype=np.int64)
    for p in range(C):
        scores += _onehot(b[:, :, p], C).sum(1) * (C - 1 - p)
    return _mask_from_scores(scores)


def irv_mask(ballots):
    """Instant runoff, mirroring elsim's rules.

    Candidates with no first preferences are eliminated before round 1.  A
    majority wins immediately.  Otherwise the lowest tally is eliminated; if
    that lowest tally is shared, the result is ambiguous and the mask becomes the
    set of candidates still alive (elsim returns None in exactly that case).
    Elimination ties therefore resolve to "co-winners" rather than to an
    arbitrary index.
    """
    b, E, V, C = _batch(ballots)
    alive = _onehot(b[:, :, 0], C).sum(1) > 0          # zero-vote candidates out
    result = np.zeros((E, C), dtype=bool)
    done = np.zeros(E, dtype=bool)
    BIG = 10 ** 9
    for _ in range(C):
        if done.all():
            break
        alive_in_rank = np.take_along_axis(alive[:, None, :].repeat(V, 1), b, axis=2)
        pos = alive_in_rank.argmax(2)
        first = np.take_along_axis(b, pos[:, :, None], axis=2)[:, :, 0]
        counts = _onehot(first, C).sum(1).astype(np.int64)
        counts = np.where(alive, counts, -1)
        top = counts.max(1)
        majority = (top > V / 2) & ~done
        result[majority] = (counts == top[:, None])[majority] & alive[majority]
        done |= majority

        scor = np.where((counts > 0) & alive, counts, BIG)
        lowest = scor.min(1)
        at_low = scor == lowest[:, None]
        ambiguous = (at_low.sum(1) > 1) & ~done
        result[ambiguous] = alive[ambiguous]
        done |= ambiguous

        eliminate = ~done & ~ambiguous
        if eliminate.any():
            rows = np.flatnonzero(eliminate)
            alive[rows, at_low.argmax(1)[rows]] = False

    leftover = ~done
    result[leftover] = alive[leftover]
    return result


MASK_RULES = {"plurality": plurality_mask, "borda": borda_mask, "irv": irv_mask}


def sample_winners(mask, rng):
    """One winner per row, uniform over co-winners."""
    out = np.empty(len(mask), dtype=np.int64)
    for i, row in enumerate(mask):
        w = np.flatnonzero(row)
        out[i] = w[rng.integers(len(w))]
    return out


def play_noinfo(utilities, rule, n_draws=64, rng=None):
    """Best ranked ballot per voter against a flat prior over rankings.

    Returns (V, C) chosen rankings.
    """
    from experiments.ann.core import best_ballot

    rng = np.random.default_rng(rng)
    rule_fn = MASK_RULES[rule]
    V, C = utilities.shape
    grid = make_rankings(C)
    B = len(grid)
    opp = grid[rng.integers(0, B, size=(n_draws, V - 1))]
    ballots = np.empty((B * n_draws, V, C), dtype=np.int64)
    ballots[:, :V - 1] = np.tile(opp, (B, 1, 1))
    ballots[:, V - 1] = np.repeat(grid, n_draws, axis=0)
    mask = rule_fn(ballots)                                  # (B*D, C)
    n_win = mask.sum(1)
    util = np.empty((V, B))
    for v in range(V):
        util[v] = ((mask * utilities[v]).sum(1) / n_win).reshape(B, n_draws).mean(1)
    return grid[np.array([best_ballot(row, rng) for row in util])]
