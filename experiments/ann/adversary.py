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


# --- optimised attack: coordinate descent over the coalition's ballots --------
# The hand-crafted strategies above are stage-3 "classical" strategies.  The
# point of the project is to let a search converge on the best available
# distortion, so that systems are compared by what an optimiser can actually
# extract from their ballot space, not by which classic trick we happened to
# pick for them.

def _points(system, grid, n_cands):
    """Contribution of one ballot to each candidate's tally."""
    if system in ('approval', 'score'):
        return grid.astype(np.int64)
    return (n_cands - 1 - grid).astype(np.int64)      # borda: rank -> points


def attack(system, fraction=0.3, n_elections=100, n_voters=101, n_cands=5,
           sweeps=3, payoff='society', seed=20261209):
    """Coordinate descent over the coalition's ballots.

    payoff='society'   minimises social utility (pure sabotage)
    payoff='coalition' maximises the coalition's own utility, which is what the
    spec describes: voters distort to make their own candidate win.
    """
    from experiments.ann.core import ballot_grid

    grid = ballot_grid(n_cands, kind='approval' if system == 'approval' else 'score')
    pts = _points(system, grid, n_cands)
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)
    rng = np.random.default_rng(seed)
    sue_v = []
    for u in U:
        ballots = honest_ballots(u, system).astype(np.int64)
        totals = (ballots if system != 'borda' else (n_cands - 1 - ballots)).sum(0)
        k = int(round(fraction * n_voters))
        for _ in range(sweeps):
            for i in rng.permutation(k):
                old = ballots[i]
                old_pts = pts[np.flatnonzero((grid == old).all(1))[0]]
                base = totals - old_pts
                cand = base[None, :] + pts                    # (B, C)
                winner = cand.argmax(1)
                if payoff == 'society':
                    j = int(u.sum(0)[winner].argmin())
                else:
                    j = int(u[:k].sum(0)[winner].argmax())
                ballots[i] = grid[j]
                totals = base + pts[j]
        sue_v.append(sue(u[None], [int(totals.argmax())]))
    return float(np.mean(sue_v))
