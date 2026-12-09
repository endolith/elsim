"""
Voter side of the adversarial experiment: no hand-designed strategies.

A voter is defined by (a) their utility vector and (b) an optimizer over the
ballot space.  Nothing else.  Given a belief about what the other voters are
writing, the voter enumerates every ballot they are allowed to submit and picks
the one that maximises their own expected utility.  For small candidate counts
that optimum is exact, so "learning to game the system" is a solved subproblem
and the interesting question stays on the rule side.

Beliefs are modelled the way a voter actually has them: a finite sample ("poll")
of the other voters' current ballots.  Small samples make a voter feel pivotal;
large samples approximate full information.  Scenario A uses a small sample
(no polling), scenario B a large one.
"""
from __future__ import annotations

import numpy as np

from elsim.strategies import honest_normed_scores


def ballot_grid(n_cands, max_score=5, kind="score"):
    """Every ballot a voter may submit, shape (B, n_cands)."""
    if kind == "score":
        return np.stack(np.meshgrid(*[np.arange(max_score + 1)] * n_cands,
                                     indexing="ij"), -1).reshape(-1, n_cands)
    if kind == "approval":
        return np.stack(np.meshgrid(*[np.arange(2)] * n_cands,
                                     indexing="ij"), -1).reshape(-1, n_cands)
    raise ValueError(kind)


def honest_ballots(utilities, kind="score", max_score=5):
    if kind == "score":
        return np.asarray(honest_normed_scores(utilities, max_score=max_score))
    # approval: honest threshold at the mean utility
    return (utilities > utilities.mean(1, keepdims=True)).astype(int)


def best_response(utilities, ballots, grid, poll_size=64, n_draws=32, rng=None,
                  continuous=True):
    """Each voter's utility-maximising ballot given a poll of the others.

    `utilities` (V, C), `ballots` (V, C) current, `grid` (B, C).
    Returns (V,) indices into `grid`.

    With `continuous=True` the voter's belief about the other voters' totals is a
    Gaussian fitted to their poll sample and scaled up to the full electorate,
    so expected utilities are smooth and the optimum is not a coin flip among
    exact ties.  With `continuous=False` the belief is the raw samples.
    """
    rng = np.random.default_rng(rng)
    n_v, n_c = utilities.shape
    n_b = grid.shape[0]
    idx_others = ~np.eye(n_v, dtype=bool)
    best = np.empty(n_v, dtype=int)
    for v in range(n_v):
        opp = ballots[idx_others[v]]                       # (V-1, C)
        draws = rng.integers(0, opp.shape[0], size=(n_draws, poll_size))
        polled = opp[draws]                                # (D, K, C)
        if continuous:
            mu = polled.mean(1) * (n_v - 1)                # scale to electorate
            sd = polled.std(1) * np.sqrt(n_v - 1) + 1e-6
            totals = mu + sd * rng.standard_normal((n_draws, n_c))
        else:
            totals = opp[draws].sum(1)                     # (D, C)
        winners = (totals[:, None, :] + grid[None, :, :]).argmax(2)  # (D, B)
        util = utilities[v][winners].mean(0)               # (B,)
        best[v] = int(util.argmax())
    return best


def iterate(utilities, grid, rounds=8, poll_size=64, n_draws=8, kind="score",
            max_score=5, verbose=True):
    """Best-response (fictitious-play) dynamics. Returns ballots per round."""
    ballots = honest_ballots(utilities, kind=kind, max_score=max_score)
    history = [ballots.copy()]
    for r in range(rounds):
        idx = best_response(utilities, ballots, grid, poll_size=poll_size,
                            n_draws=n_draws, rng=r)
        ballots = grid[idx]
        history.append(ballots.copy())
        if verbose:
            print(f"round {r+1}: mean |ballot - honest| = "
                  f"{np.abs(ballots - honest_ballots(utilities, kind, max_score)).mean():.2f}")
    return history
