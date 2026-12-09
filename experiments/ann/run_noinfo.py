"""
Generic no-information runner: each voter best-responds once to a flat prior
over legal ballots, for any ballot format and electorate model.

Speed trick: the belief is identical for every voter, so the winner array
(D draws x B ballots) is computed once per election and all voters index into
it.  A test checks this against the naive per-voter computation.

Electorates: '2D' / '1D' normal spatial, or 'IC' (impartial culture,
independent uniform utilities).
"""
import numpy as np

from elsim.elections import random_utilities
from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from experiments.ann.voters import ballot_grid, honest_ballots


def utilities_for(n_elections, n_voters, n_cands, electorate, seed):
    if electorate == "IC":
        rng = np.random.default_rng(seed)
        return np.stack([random_utilities(n_voters, n_cands, random_state=rng)
                         for _ in range(n_elections)])
    dims = 1 if electorate == "1D" else 2
    return make_elections(n_elections, n_voters=n_voters, n_cands=n_cands,
                          dims=dims, seed=seed)


def winners_for(grid, n_voters, n_draws, rng):
    """(D, B) winner for every hypothetical ballot against a flat prior."""
    prof = grid[rng.integers(0, len(grid), size=(n_draws, n_voters - 1))]
    totals = prof.sum(1)                                        # (D, C)
    return (totals[:, None, :] + grid[None, :, :]).argmax(2)    # (D, B)


def play(U, grid, n_draws, rng):
    winners = winners_for(grid, len(U), n_draws, rng)
    util = U[:, winners].mean(1)                                # (V, B)
    best = util.max(1, keepdims=True)
    aset = util >= best - 1e-12
    idx = np.array([rng.choice(np.flatnonzero(a)) for a in aset])
    return grid[idx]


def run(n_elections=1000, n_voters=9, n_cands=5, kind="approval",
        max_score=5, electorate="2D", n_draws=200, seed=20261209):
    rng = np.random.default_rng(seed)
    grid = ballot_grid(n_cands, max_score=max_score, kind=kind)
    U = utilities_for(n_elections, n_voters, n_cands, electorate, seed)
    cw = condorcet_winners(U)
    uw = utility_winners(U)
    s, c, u_ok, appr = [], [], [], []
    for i, u in enumerate(U):
        b = play(u, grid, n_draws, rng)
        w = int(b.sum(0).argmax())
        s.append(sue(u[None], [w]))
        c.append(np.nan if cw[i] < 0 else 100.0 * (w == cw[i]))
        u_ok.append(100.0 * (w == uw[i]))
        appr.append(b.sum(1).mean())
    c = np.array(c, float)
    return dict(sue=float(np.mean(s)), ce=float(np.nanmean(c)),
                n_ce=int((~np.isnan(c)).sum()), uw=float(np.mean(u_ok)),
                ballot_load=float(np.mean(appr)))


if __name__ == "__main__":
    import time
    for kind, ms in (("approval", 5), ("score", 5)):
        for el in ("2D", "1D", "IC"):
            t0 = time.time()
            r = run(n_elections=50, kind=kind, max_score=ms, electorate=el,
                    n_draws=64)
            print(f"{kind:9s} {el:2s}: " + "  ".join(f"{k} {v:.1f}" for k, v in r.items())
                  + f"   {time.time()-t0:.0f}s")
