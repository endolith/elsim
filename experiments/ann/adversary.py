"""
Adversarial manipulation: how much can an electorate take from a rule?

The motivating question is not "which system scores best when everyone optimises
independently" but "a rule designed as if ballots were sincere, against voters
who know it and coordinate".  Here a coalition of size f*N replaces its honest
ballots with the manipulation that damages social utility most for its shape:

    approval  bullet      - approve only your own favourite
    score     max-min     - 5 for your favourite, 0 for everyone else
    borda     burial      - favourite first, rivals in reverse order
    irv       burial      - favourite first, rivals in reverse order

The coalition is not required to benefit: this measures *harm*, i.e. how much
social utility a coordinated group can destroy, which is the quantity a rule
that "ignores strategy" is exposed to.

V, C and the electorate are conditions, not treatments: results are per
condition, and systems are ranked inside each.
"""
import numpy as np

from elsim.methods import approval, borda, fptp, irv, score
from experiments.ann.harness import (make_elections, sue, condorcet_winners,
                                     utility_winners)
from elsim.strategies import (approval_optimal, honest_normed_scores,
                              honest_rankings)

METHODS = {'approval': approval, 'score': score, 'borda': borda, 'irv': irv}


def honest_ballots(utilities, system):
    if system == 'approval':
        return approval_optimal(utilities)
    if system == 'score':
        return np.rint(honest_normed_scores(utilities, max_score=5)).astype(np.int8)
    return honest_rankings(utilities)          # borda, irv


def manipulate(utilities, system):
    """The damaging ballot for each voter, given their own utilities."""
    n = len(utilities)
    if system == 'approval':
        ballots = np.zeros((n, utilities.shape[1]), dtype=np.uint8)
        ballots[np.arange(n), utilities.argmax(1)] = 1
        return ballots
    if system == 'score':
        ballots = np.zeros((n, utilities.shape[1]), dtype=int)
        ballots[np.arange(n), utilities.argmax(1)] = 5
        return ballots
    # ranked: favourite first, the rest from worst to best
    order = np.argsort(utilities, axis=1)                # ascending utility
    fav = order[:, -1:]
    rest = order[:, :-1]                                 # worst ... second best
    return np.concatenate([fav, rest], axis=1).astype(np.uint8)


def run(system, fraction=0.3, n_elections=200, n_voters=101, n_cands=5, seed=20261209):
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)
    method = METHODS[system]
    sue_v, ce_v = [], []
    for u in U:
        ballots = honest_ballots(u, system)
        k = int(round(fraction * n_voters))
        if k:
            ballots = ballots.copy()
            ballots[:k] = manipulate(u[:k], system)
        w = method(ballots, tiebreaker='random')
        sue_v.append(sue(u[None], [w]))
        cw = condorcet_winners(u[None])[0]
        ce_v.append(np.nan if cw < 0 else 100.0 * (w == cw))
    return float(np.mean(sue_v)), float(np.nanmean(ce_v))


if __name__ == "__main__":
    import time
    print(f"{'system':>9} {'honest':>8} {'f=10%':>8} {'f=30%':>8}   damage 30%")
    for system in METHODS:
        t0 = time.time()
        h = run(system, fraction=0.0)[0]
        a = run(system, fraction=0.10)[0]
        b = run(system, fraction=0.30)[0]
        print(f"{system:>9} {h:>8.1f} {a:>8.1f} {b:>8.1f}   {h-b:>6.1f}   {time.time()-t0:.0f}s",
              flush=True)
