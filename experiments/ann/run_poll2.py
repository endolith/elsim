"""
Polling condition, take two.

A poll samples `n` respondents from the electorate of N voters and reports the
mix of ballots they would cast.  Voters see that mix with the sampling error
implied by `n`: the belief about the population's ballot distribution is a
Dirichlet posterior over the 32 approval ballots, and each voter's opponents
are drawn from it.  This is what a poll actually delivers - an estimate of a
population quantity with a confidence interval - rather than a look at a few
individual ballots.

A voter with no information at all is the p = uniform case; a perfect poll is
n = N.
"""
import numpy as np

from experiments.ann.core import ballot_grid, expected_utility
from experiments.ann.harness import (make_elections, sue, condorcet_winners,
                                     utility_winners)


def run(n_poll=100, n_elections=100, n_voters=1001, n_cands=5, n_draws=128,
        seed=20261209):
    rng = np.random.default_rng(seed)
    grid = ballot_grid(n_cands, kind='approval')
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)
    cw = condorcet_winners(U)
    uw = utility_winners(U)
    s, c, u_ok = [], [], []
    for i, u in enumerate(U):
        honest = (u > u.mean(1, keepdims=True)).astype(np.int64)
        ids = np.array([np.flatnonzero((grid == row).all(1))[0] for row in honest])
        if n_poll is None:                      # no information at all
            counts = np.ones(len(grid))
        else:
            ids_poll = rng.choice(n_voters, size=min(n_poll, n_voters), replace=False)
            counts = np.bincount(ids[ids_poll], minlength=len(grid)) + 0.5

        winners = np.empty((n_draws, len(grid)), dtype=np.int64)
        for d in range(n_draws):
            p = rng.dirichlet(counts)
            opp = rng.multinomial(n_voters - 1, p) @ grid            # totals
            winners[d] = (opp[None, :] + grid).argmax(1)
        util = u[:, winners].mean(1)                                  # (V, B)
        best = util.max(1, keepdims=True)
        pick = np.array([np.flatnonzero(row >= b - 1e-12)[0]
                         for row, b in zip(util, best[:, 0])])
        ballots = grid[pick]
        w = int(ballots.sum(0).argmax())
        s.append(sue(u[None], [w]))
        c.append(np.nan if cw[i] < 0 else 100.0 * (w == cw[i]))
        u_ok.append(100.0 * (w == uw[i]))
    c = np.array(c, float)
    return dict(sue=float(np.mean(s)), sue_se=float(np.std(s, ddof=1) / np.sqrt(len(s))),
                ce=float(np.nanmean(c)), n_ce=int((~np.isnan(c)).sum()),
                uw=float(np.mean(u_ok)))


if __name__ == "__main__":
    import time
    print(f"{'poll n':>7} {'SUE':>6} {'CE':>6} {'UW%':>6}   (N = 1001 voters)")
    for n in (10, 100, 1000, 1001):
        t0 = time.time()
        r = run(n_poll=n, n_elections=40)
        print(f"{n:>7} {r['sue']:>6.1f} {r['ce']:>6.1f} {r['uw']:>6.1f}   {time.time()-t0:.0f}s",
              flush=True)
