"""
Voter side of the adversarial experiment: no hand-designed strategies.

A voter is (a) a utility vector and (b) an optimizer over the ballot space.
Nothing else.  For small candidate counts the ballot space is finite and small
(approval 2^m, score (s+1)^m, ranked m!), so the utility-maximising ballot is
found by enumeration: exact, no architecture, no strategy library, no
hand-tuned "lie model".

The ballot a voter prefers depends on what they expect the *others* to write.
That belief is a poll: the voter observes some of the other ballots and guesses
the rest, with an honest finite-population correction, so that observing
everybody (poll_size = V-1) leaves exactly zero uncertainty.
"""
from __future__ import annotations

import numpy as np

from elsim.strategies import honest_normed_scores


def ballot_grid(n_cands, max_score=5, kind="score"):
    """Every ballot a voter may submit, shape (B, n_cands)."""
    if kind == "score":
        grids = np.meshgrid(*[np.arange(max_score + 1)] * n_cands, indexing="ij")
    elif kind == "approval":
        grids = np.meshgrid(*[np.arange(2)] * n_cands, indexing="ij")
    else:
        raise ValueError(kind)
    return np.stack(grids, -1).reshape(-1, n_cands).astype(np.uint8)


def honest_ballots(utilities, kind="score", max_score=5):
    if kind == "score":
        return np.asarray(honest_normed_scores(utilities, max_score=max_score))
    return (utilities > utilities.mean(1, keepdims=True)).astype(np.uint8)


def best_ballot(utility, others, grid, poll_size=None, n_draws=32, rng=None,
                honest=None):
    """Index into `grid` of the ballot maximising this voter's expected utility.

    `others` is the (V-1, C) array of what the other voters are currently
    writing.  `poll_size` is how many of those the voter has observed; the
    unobserved remainder is imputed from the sample (finite-population
    correction), so poll_size = len(others) means full information.
    """
    rng = np.random.default_rng(rng)
    n_others = others.shape[0]
    k = n_others if poll_size is None else min(poll_size, n_others)
    if poll_size == 0:
        # No polling: the voter knows nothing about individual ballots, only that
        # the others are exchangeable draws from the population's behaviour, which
        # is estimated from the profile the dynamics already hold (mean field).
        picked = others[rng.integers(0, n_others, size=n_others)]
    elif k < n_others:
        picked = others[rng.choice(n_others, size=k, replace=False)]
    else:
        picked = others
    remaining = n_others - k
    base = picked.sum(0)
    mu_rem = picked.mean(0) * remaining
    sd_rem = picked.std(0) * np.sqrt(remaining)   # exactly 0 when nothing is unobserved
    totals = ((base + mu_rem)[None, :]
              + sd_rem[None, :] * rng.standard_normal((n_draws, utility.size)))
    winners = (totals[:, None, :] + grid[None, :, :]).argmax(2)   # (D, B)
    util = utility[winners].mean(0)                                # (B,)
    # Ties are common and real: if a voter cannot change the outcome, every
    # ballot is equally good.  Break the tie toward the honest ballot (voters
    # are assumed to have no reason to misrepresent when it costs nothing),
    # otherwise pick uniformly at random.
    best = np.flatnonzero(util >= util.max() - 1e-9)
    if honest is not None and best.size > 1:
        # int, not uint8: subtracting unsigned ballots wraps (0 - 5 -> 251), which
        # silently made "vote as little as possible" the closest-to-honest choice.
        dist = np.abs(grid[best].astype(int) - honest.astype(int)).sum(1)
        best = best[[int(np.argmin(dist))]] if dist.min() == 0 else best[dist == dist.min()]
    return int(best[rng.integers(best.size)])


def best_response(utilities, ballots, grid, poll_size=None, n_draws=32, rng=None,
                  kind="score"):
    """Simultaneous best response for every voter. Returns (V,) grid indices."""
    rng = np.random.default_rng(rng)
    out = np.empty(len(utilities), dtype=int)
    for v in range(len(utilities)):
        others = np.delete(ballots, v, axis=0)
        out[v] = best_ballot(utilities[v], others, grid,
                             poll_size=poll_size, n_draws=n_draws, rng=rng,
                             honest=honest_ballots(utilities[v][None], kind)[0])
    return out


def iterate(utilities, grid, rounds=10, poll_size=None, n_draws=32, kind="score",
            max_score=5, order="sequential", verbose=False, rng=None):
    """Best-response dynamics over the voter population.

    order="sequential" updates one voter at a time (Gauss-Seidel), the standard
    route to a Nash equilibrium; "simultaneous" updates everyone at once, which
    overshoots.  Returns ballot profiles per round, starting from honest.
    """
    rng = np.random.default_rng(rng)
    ballots = honest_ballots(utilities, kind=kind, max_score=max_score).astype(np.uint8)
    honest = ballots.copy()
    history = [ballots.copy()]
    for r in range(rounds):
        if order == "sequential":
            for v in rng.permutation(len(utilities)):
                others = np.delete(ballots, v, axis=0)
                ballots[v] = grid[best_ballot(utilities[v], others, grid,
                                              poll_size=poll_size,
                                              n_draws=n_draws, rng=rng,
                                              honest=honest[v])]
        else:
            ballots = grid[best_response(utilities, ballots, grid,
                                         poll_size=poll_size, n_draws=n_draws,
                                         rng=rng)].astype(np.uint8)
        history.append(ballots.copy())
        if verbose:
            print(f"round {r+1}: mean |ballot - honest| = "
                  f"{np.abs(ballots.astype(int) - honest).mean():.2f}")
    return history
