"""
E11: symmetric mixed-strategy equilibrium by regret matching (CFR).

The no-information game: each voter knows only their own utilities and the
distribution they were drawn from; the common knowledge is the equilibrium
strategy sigma(u) -> distribution over ballots.  Iterated best response (E8)
approximates that with pure strategies and can cycle; regret matching converges
to a mixed equilibrium.

Mean-field: all voters play the same sigma, so the belief is the population
average mix, re-sampled each iteration.  A population of P voters drawn from the
electorate supplies sigma at P points of utility space; evaluation reuses those
voters (a lookup limit noted in the docs).
"""
import numpy as np

from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from experiments.ann.voters import ballot_grid
from experiments.ann.run_population import expected_utility_matrix


def symmetric_cfr(U_pop, grid, n_voters, iters=200, n_draws=200, rng=None):
    rng = np.random.default_rng(rng)
    P, B = len(U_pop), len(grid)
    regret = np.zeros((P, B))
    strat = np.full((P, B), 1.0 / B)
    avg = np.zeros((P, B))
    for _ in range(iters):
        sigma = strat.mean(0)                          # symmetric belief
        prof = grid[rng.choice(B, size=(n_draws, n_voters - 1), p=sigma)]
        util = expected_utility_matrix(U_pop, prof, grid, chunk=64)   # (P, B)
        regret += util - (strat * util).sum(1, keepdims=True)
        pos = np.clip(regret, 0, None)
        tot = pos.sum(1, keepdims=True)
        strat = np.where(tot > 0, pos / np.maximum(tot, 1e-12), 1.0 / B)
        avg += strat
    return avg / avg.sum(1, keepdims=True)


def mix_for(u, U_pop, mix, k=5):
    """Strategy for a *new* voter: average the mixes of the k nearest population
    voters in utility space.  (The mix is learned per utility vector, so it must
    be looked up, not borrowed from an arbitrary population member.)"""
    d = ((U_pop - u) ** 2).sum(1)
    nn = np.argpartition(d, k)[:k]
    out = mix[nn].mean(0)
    return out / out.sum()


def play_from_mix(batch_strat, grid, rng):
    """Sample one ballot per row of `batch_strat` (P, B) -> (P, C)."""
    cum = np.cumsum(batch_strat, axis=1)
    u = rng.random(len(batch_strat))[:, None] * cum[:, -1:]
    idx = (cum < u).sum(1).clip(0, grid.shape[0] - 1)
    return grid[idx]


def run(n_elections=1000, n_voters=9, n_cands=5, n_pop=150, iters=200,
        n_draws=200, reps=20, seed=20261209):
    rng = np.random.default_rng(seed)
    grid = ballot_grid(n_cands, kind="approval")
    U_pop = make_elections(1, n_voters=n_pop, n_cands=n_cands, seed=seed)[0]
    mix = symmetric_cfr(U_pop, grid, n_voters, iters=iters, n_draws=n_draws, rng=rng)

    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed + 7)
    cw = condorcet_winners(U)
    has = cw >= 0
    sigma = mix.mean(0)                      # the symmetric equilibrium belief
    s, c, uw, appr, setsize = [], [], [], [], []
    for i, u in enumerate(U):
        # A voter's own equilibrium strategy is a best response to sigma; it is
        # NOT another voter's mix.  (Averaging mixes across voters with different
        # preferences is meaningless - it fabricates ballots nobody wants.)
        prof = grid[rng.choice(len(grid), size=(n_draws, n_voters - 1), p=sigma)]
        util = expected_utility_matrix(u, prof, grid)          # (V, B)
        top = util.max(1, keepdims=True)
        aset = util >= top - 1e-9
        setsize.append(aset.sum(1).mean())
        pick = np.array([rng.choice(np.flatnonzero(a)) for a in aset])
        ballots = grid[pick]
        w = int(ballots.sum(0).argmax())
        s.append(sue(u[None], [w]))
        c.append(np.nan if cw[i] < 0 else 100.0 * (w == cw[i]))
        uw.append(100.0 * (w == utility_winners(u[None])[0]))
        appr.append(ballots.sum(1).mean())
    c = np.array(c, float)
    return dict(sue=float(np.mean(s)), ce=float(np.nanmean(c)),
                n_ce=int((~np.isnan(c)).sum()), uw=float(np.mean(uw)),
                approvals=float(np.mean(appr)), best_response_set=float(np.mean(setsize)))


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = run(n_elections=100)
    print({k: round(v, 1) for k, v in r.items()}, f"{time.time()-t0:.0f}s")
