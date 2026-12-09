"""
Metric + baseline harness for the "learn a voting rule" experiment.

Metrics
-------
SUE (social utility efficiency, a.k.a. VSE), following the convention already
used in this repo's examples (weber_1977_verify_vote_for_k.py):

    SUE = (U_winner - U_average_candidate) / (U_utilitarian - U_average_candidate)

so 100 % means "always picks the utilitarian winner" and 0 % means "no better
than a random candidate".  Reported as a percentage.

CE (Condorcet efficiency) = fraction of elections, restricted to those that
*have* a Condorcet winner, where the method picks that winner.

Known caveats: the exact SUE normalization is under discussion upstream
(elsim issues/PRs 88, 118, 119, 129).  Absolute numbers may shift a little when
that settles; comparisons between methods should be unaffected.
"""
from __future__ import annotations

import warnings

import numpy as np

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Numba not installed")
    from elsim.elections import normal_electorate, normed_dist_utilities
    from elsim.methods import (
        approval, borda, condorcet, fptp, irv, score, star, utility_winner,
    )
    from elsim.strategies import approval_optimal, honest_normed_scores


def make_elections(n_elections, n_voters=1000, n_cands=5, dims=2, corr=0.0,
                   disp=1.0, seed=0):
    """Spatial-model utility matrix, shape (n_elections, n_voters, n_cands)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_elections, n_voters, n_cands))
    for i in range(n_elections):
        v, c = normal_electorate(n_voters, n_cands, dims=dims, corr=corr,
                                 disp=disp, random_state=rng)
        out[i] = normed_dist_utilities(v, c)
    return out


def sue(utilities, winners):
    """SUE in percent. `utilities` (E, V, C), `winners` (E,)."""
    winners = np.asarray(winners)
    idx = np.broadcast_to(winners[:, None, None], utilities.shape[:2] + (1,))
    u = np.take_along_axis(utilities, idx, axis=2)[:, :, 0].mean(1)
    u_ut = utilities.mean(1).max(1)
    u_avg = utilities.mean(2).mean(1)
    return float(100 * np.mean((u - u_avg) / (u_ut - u_avg)))


def condorcet_winners(utilities):
    """Index of the Condorcet winner per election, -1 where there is none.

    Uses the honest rankings implied by the utilities (which is what the
    Condorcet criterion is defined on).
    """
    n_elections = utilities.shape[0]
    out = np.full(n_elections, -1, dtype=int)
    for i, u in enumerate(utilities):
        # pairwise[ a, b ] = number of voters preferring a over b
        pref = u[:, :, None] > u[:, None, :]
        pairwise = pref.sum(0)
        beat_all = (pairwise > (u.shape[0] / 2)).sum(1) == u.shape[1] - 1
        n_win = beat_all.sum()
        if n_win == 1:
            out[i] = int(np.argmax(beat_all))
    return out


def ce(utilities, winners):
    """Condorcet efficiency in percent, restricted to elections with a CW."""
    cw = condorcet_winners(utilities)
    has = cw >= 0
    if not has.any():
        return float("nan")
    return float(100 * np.mean(np.asarray(winners)[has] == cw[has]))


def utility_winners(utilities):
    """Utilitarian winner per election: highest total utility."""
    return utilities.sum(1).argmax(1)


def ballots_for(method_name, utilities, max_score=5):
    """Honest ballots of the right shape for `method_name`. (E, V, C) -> list."""
    if method_name in ("score", "star"):
        return [honest_normed_scores(u, max_score=max_score) for u in utilities]
    if method_name == "approval":
        return [approval_optimal(u) for u in utilities]
    if method_name in ("irv", "borda", "condorcet", "fptp"):
        return [np.argsort(-u, axis=1) for u in utilities]  # descending ranking
    raise ValueError(method_name)


def copeland_from_ranking(ranking):
    """Fallback winner for methods that can return None (e.g. Condorcet cycles)."""
    n_c = ranking.shape[1]
    pref = ranking[:, :, None] < ranking[:, None, :]  # a ranked above b
    return int(pref.sum(0).sum(1).argmax())


def _winner(method, ballot):
    w = method(ballot)
    return copeland_from_ranking(ballot) if w is None else int(w)


METHODS = {
    "score": score,
    "approval": approval,
    "irv": irv,
    "borda": borda,
    "fptp": fptp,
    "star": star,
    "condorcet": condorcet,
}


def baseline_table(utilities, max_score=5):
    """SUE and CE for utility_winner plus every fixed method, honest voters."""
    winners_uw = utility_winners(utilities)
    rows = {"utility_winner": (sue(utilities, winners_uw), ce(utilities, winners_uw))}
    for name, method in METHODS.items():
        w = [_winner(method, b) for b in ballots_for(name, utilities, max_score=max_score)]
        rows[name] = (sue(utilities, w), ce(utilities, w))
    return rows
