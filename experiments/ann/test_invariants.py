"""
Invariants that must hold whatever the condition is.  These exist because
several reported numbers were wrong for plumbing reasons (unsigned wrap in a
tie-break, injected epsilon noise, strategies averaged across different people,
dynamics reported as equilibrium).  Every test here is something a bug would
break while the code still "ran fine".

Run: python -m experiments.ann.test_invariants
"""
import numpy as np

from elsim.strategies import approval_optimal
from experiments.ann.voters import ballot_grid, honest_ballots
from experiments.ann.run_population import expected_utility_matrix
from experiments.ann.harness import make_elections, sue, ce, utility_winners

ok, fail = [], []


def check(name, cond, detail=""):
    (ok if cond else fail).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


rng = np.random.default_rng(0)

# 1. the ballot grid is complete and canonical
grid = ballot_grid(5, kind="approval")
check("approval grid has 2^C distinct ballots",
      len(grid) == 32 and len({tuple(r) for r in grid}) == 32)

# 2. fast expected-utility matches a naive implementation
def slow(u, profiles, g):
    return np.array([u[(profiles.sum(1) + b).argmax(1)].mean() for b in g])

U = make_elections(1, n_voters=6, n_cands=5, seed=1)[0]
prof = grid[rng.integers(0, 32, size=(300, 5))]
check("fast expected utility == naive implementation",
      np.allclose(expected_utility_matrix(U, prof, grid), [slow(u, prof, grid) for u in U]))

# 3. approval dominance: approving your favourite weakly dominates approving nothing
zero = np.flatnonzero((grid == 0).all(1))[0]
util = expected_utility_matrix(U, prof, grid)
# each voter compares approving *their own* favourite with approving nothing
fav = [np.flatnonzero((grid == np.eye(5, dtype=int)[u.argmax()]).all(1))[0] for u in U]
slack = np.array([util[i, fav[i]] - util[i, zero] for i in range(len(U))])
check("approving favourite >= approving nothing (every voter)",
      bool((slack >= -1e-12).all()), f"min slack {slack.min():.3f}")

# 4. all-zero and all-one ballots are never uniquely optimal
one = np.flatnonzero((grid == 1).all(1))[0]
mx = util.max(1)
check("all-zero never *uniquely* optimal",
      bool(not np.any((util[:, zero] >= mx - 1e-12) & (util[:, zero] - util[:, np.arange(32) != zero].max(1) > 1e-9))))
check("all-one never *uniquely* optimal",
      bool(not np.any((util[:, one] >= mx - 1e-12) & (util[:, one] - util[:, np.arange(32) != one].max(1) > 1e-9))))

# 5. the chosen ballot really is an argmax of the voter's expected utilities
from experiments.ann.voters import best_ballot
from experiments.ann.run_population import pick
idx, _ = pick(util, np.random.default_rng(1))
check("returned ballot is an argmax of expected utility",
      bool(np.allclose(util[np.arange(len(U)), idx], util.max(1))),
      "catches index/argument-swap slips")

# 6. metric sanity
U2 = make_elections(20, n_voters=9, n_cands=5, seed=2)
uw = utility_winners(U2)
check("SUE of the utilitarian winner == 100", np.isclose(np.mean(sue(U2, uw)), 100.0))
check("SUE of the worst candidate < 5",
      float(np.mean([sue(u[None], [np.argmin(u.sum(0))]) for u in U2])) < 5.0)

# 7. honest approval is Merrill's rule (what the docs now say it is)
check("approval 'honest' == approval_optimal",
      np.array_equal(honest_ballots(U2[0], kind="approval"), approval_optimal(U2[0])))

# 8. reproducibility: same seed, same numbers
from experiments.ann.run_simple import run as run_e1
a = run_e1(n_elections=20, n_draws=300)
b = run_e1(n_elections=20, n_draws=300)
check("same seed -> identical results", a == b)

# 9. the shared-winner speed-up must equal a naive per-voter computation
from experiments.ann.run_noinfo import winners_for
from experiments.ann.voters import ballot_grid as bg
g3 = bg(3, max_score=5, kind="score")
U3 = make_elections(1, n_voters=4, n_cands=3, seed=7)[0]
r = np.random.default_rng(3)
# same hypothetical profiles through both paths
prof = g3[r.integers(0, len(g3), size=(60, 3))]
w_shared = (prof.sum(1)[:, None, :] + g3[None, :, :]).argmax(2)
fast = U3[:, w_shared].mean(1)
naive = expected_utility_matrix(U3, prof, g3)
check("shared-winner fast path == naive per-voter path",
      bool(np.allclose(fast, naive)), f"max diff {np.abs(fast-naive).max():.2e}")

print(f"\n{len(ok)} passed, {len(fail)} failed")
