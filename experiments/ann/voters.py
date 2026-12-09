"""
Voter side of the adversarial experiment: no hand-designed strategies.

A voter is (a) a utility vector and (b) an optimizer over the ballot space.
For small candidate counts the ballot space is finite and small (approval 2^m,
score (s+1)^m), so the utility-maximising ballot is found by enumerating it:
exact, no architecture, no strategy library, no hand-tuned "lie model".

Nothing here decides *for* the voter.  Where several ballots are exactly equally
good (a genuine tie, which happens when the voter cannot change the outcome)
the tie is resolved uniformly at random and the tie rate is reported, rather
than broken by a behavioural assumption.
"""
from __future__ import annotations

import numpy as np

from experiments.ann.core import (ballot_grid, best_ballot as _core_best,
                                  expected_utility, honest_ballots)


# ---------------------------------------------------------------- beliefs
# A belief is a set of hypothetical election profiles the voter reasons about:
# shape (D, V-1, C).  It never uses the ballots of the other real voters unless
# the condition explicitly says the voter is informed.

def belief_uniform(n_draws, n_others, grid, rng):
    """Ignorance: every legal ballot equally likely, independently."""
    return grid[rng.integers(0, len(grid), size=(n_draws, n_others))]


def belief_bernoulli(n_draws, n_others, grid, rng):
    """Ignorance, alternative: each candidate independent coin flip."""
    return (rng.random((n_draws, n_others, grid.shape[1])) < 0.5).astype(np.int64)


def belief_from_profile(profiles, n_draws, n_others, grid, rng):
    """Population behaviour: resample from the ballots actually being written.

    Used by the equilibrium (mean-field / polling) conditions, never by the
    no-information one.
    """
    profiles = np.atleast_2d(profiles)
    idx = rng.integers(0, len(profiles), size=(n_draws, n_others))
    return profiles[idx]


# ------------------------------------------------------------- decisions

def best_ballot(utility, profiles, grid, rng):
    """(index, tied?) — the best ballot for one voter; ties broken at random."""
    row = expected_utility(np.asarray(utility, float)[None, :], profiles, grid)[0]
    tied = row.size - 1 > int(np.sum(row >= row.max() - 1e-12)) - 1
    return _core_best(row, rng), bool(np.sum(row >= row.max() - 1e-12) > 1)


def best_response(utilities, profiles, grid, rng):
    out = np.empty(len(utilities), dtype=np.int64)
    ties = np.empty(len(utilities), dtype=bool)
    for v in range(len(utilities)):
        out[v], ties[v] = best_ballot(utilities[v], profiles[v], grid, rng)
    return out, ties


def iterate(utilities, grid, rounds=6, belief="from_profile", n_draws=256,
            kind="score", max_score=5, verbose=False, rng=None):
    """Best-response dynamics over the voter population.

    belief="from_profile"  the voter reasons about what the others are writing
                           (mean field / polling; the informed conditions)
    belief="uniform"       the voter has no information at all; a flat prior
                           over legal ballots, independent of the realised
                           profile.  One round is then a complete answer, since
                           the belief does not move.
    """
    rng = np.random.default_rng(rng)
    ballots = honest_ballots(utilities, kind=kind, max_score=max_score)
    n_v = len(utilities)
    history, tie_rate = [ballots.copy()], []
    for r in range(rounds):
        if belief in ("uniform", "bernoulli"):
            builder = belief_uniform if belief == "uniform" else belief_bernoulli
            profiles = [builder(n_draws, n_v - 1, grid, rng) for _ in range(n_v)]
        else:
            profiles = [belief_from_profile(np.delete(ballots, v, 0), n_draws, n_v - 1, grid, rng)
                        for v in range(n_v)]
        idx, ties = best_response(utilities, profiles, grid, rng)
        ballots = grid[idx]
        history.append(ballots.copy())
        tie_rate.append(float(ties.mean()))
        if verbose:
            print(f"round {r+1}: ties {ties.mean():.0%}")
    return history, tie_rate
