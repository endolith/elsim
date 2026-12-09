"""
Condition E8: voters know a basic model of the distribution.

Instead of a flat prior over ballots (E1, no information), a voter here knows
* the distribution of preferences (the same 2-D spatial electorate everyone is
  drawn from), and
* that the other voters reason the same way.

That makes the belief the population's own strategy distribution, which has to
be solved for: fit a reference population drawn from the same electorate, let it
best-respond to itself until the ballots stop changing, and use the resulting
distribution as the belief.  No voter ever sees another voter's actual ballot,
so this is still "no polling" - it is knowledge of the *model*, not of the
people.
"""
import numpy as np

from experiments.ann.harness import make_elections, sue, ce, condorcet_winners, utility_winners
from experiments.ann.voters import ballot_grid, honest_ballots
from experiments.ann.run_simple import SEED, N_VOTERS, N_CANDS, N_ELECTIONS, N_DRAWS


def expected_utility_matrix(U, profiles, grid, chunk=64):
    """(V, B) expected utility of every ballot for every voter.

    `profiles` (D, n_others, C) are hypothetical opponent profiles; they are the
    same for all voters (exchangeable), so the winner array is shared.
    """
    totals = profiles.sum(1)                                   # (D, C)
    winners = (totals[:, None, :] + grid[None, :, :]).argmax(2)  # (D, B)
    out = np.empty((len(U), grid.shape[0]))
    for i in range(0, len(U), chunk):
        out[i:i + chunk] = U[i:i + chunk][:, winners].mean(1)
    return out


def pick(util_matrix, rng):
    """argmax per voter, ties broken uniformly at random."""
    best = util_matrix.max(1, keepdims=True)
    tie = util_matrix >= best - 1e-12
    # random choice among ties: rank uniforms, mask out non-ties
    r = rng.random(util_matrix.shape)
    r[~tie] = -1
    return r.argmax(1), tie.sum(1) > 1


def fit_population(n_pop=300, rounds=5, n_draws=2000, n_cands=N_CANDS,
                   kind="approval", seed=SEED + 1):
    """Best-respond a reference population to itself; return the ballot pool."""
    rng = np.random.default_rng(seed)
    grid = ballot_grid(n_cands, kind=kind)
    U = make_elections(1, n_voters=n_pop, n_cands=n_cands, seed=seed)[0]
    pool = grid[rng.integers(0, len(grid), size=n_pop)]          # flat prior start
    for _ in range(rounds):
        profiles = pool[rng.integers(0, n_pop, size=(n_draws, N_VOTERS - 1))]
        idx, _ = pick(expected_utility_matrix(U, profiles, grid, chunk=64), rng)
        pool = grid[idx]
    return pool


def play(U, pool, n_draws=N_DRAWS, n_cands=N_CANDS, kind="approval", seed=SEED):
    """Each voter best-responds to the population's strategy distribution."""
    rng = np.random.default_rng(seed)
    grid = ballot_grid(n_cands, kind=kind)
    out = np.empty((len(U), n_cands), dtype=int)
    profiles = pool[rng.integers(0, len(pool), size=(n_draws, len(U) - 1))]
    idx, _ = pick(expected_utility_matrix(U, profiles, grid, chunk=len(U)), rng)
    return grid[idx]


def run(n_elections=N_ELECTIONS, n_pop=300, rounds=5):
    U = make_elections(n_elections, n_voters=N_VOTERS, n_cands=N_CANDS, seed=SEED)
    pool = fit_population(n_pop=n_pop, rounds=rounds)
    rows = []
    cw = condorcet_winners(U)
    has = cw >= 0
    w = []
    for u in U:
        b = play(u, pool)
        w.append(b.sum(0).argmax())
    w = np.array(w)
    return dict(sue=float(sue(U, w)), ce=float(100 * np.mean(w[has] == cw[has])),
                n_ce=int(has.sum()), uw=float(100 * np.mean(w == utility_winners(U))),
                pool=pool)
