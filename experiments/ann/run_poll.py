"""
E9/E10: polling.  Voters see a random sample of the other voters' actual
ballots (k of V-1) and impute the unseen remainder from that sample, with an
honest finite-population variance - so k = V-1 is full information and nothing
is imputed.

Because the belief now depends on what people are actually writing, this is a
dynamic: sequential best-response rounds, SUE averaged over the later rounds
(the equilibrium mixture, not one lucky snapshot).
"""
import numpy as np

from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from experiments.ann.voters import ballot_grid, honest_ballots
from experiments.ann.run_population import expected_utility_matrix, pick


def step(U, ballots, v, grid, poll_size, n_draws, rng):
    """Best ballot for voter v given a poll of the other ballots."""
    n_v, n_c = U.shape
    others = np.delete(ballots, v, axis=0)
    k = min(poll_size, len(others))
    seen = others[rng.choice(len(others), size=k, replace=False)] if k < len(others) else others
    rem = len(others) - k
    prof = np.empty((n_draws, len(others), n_c), dtype=int)
    prof[:, :k] = seen
    if rem:
        mu = seen.mean(0)
        sd = seen.std(0) * np.sqrt(rem)
        prof[:, k:] = (mu + sd * rng.standard_normal((n_draws, rem, n_c))) > 0.5
    util = expected_utility_matrix(U[v:v + 1], prof, grid, chunk=1)[0]
    return int(pick(util[None, :], rng)[0][0])


def run(n_elections=1000, poll_size=3, rounds=6, n_draws=200, n_voters=9,
        n_cands=5, seed=20261209, mode="fictitious"):
    """Sequential best-response dynamics with a poll of `poll_size` ballots."""
    rng = np.random.default_rng(seed)
    grid = ballot_grid(n_cands, kind="approval")
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)
    cw = condorcet_winners(U)
    sue_rounds = [[] for _ in range(rounds)]
    ce_last, appr_last, uw_last = [], [], []
    for i, u in enumerate(U):
        ballots = honest_ballots(u, kind="approval")
        history = [ballots.copy()]
        for r in range(rounds):
            for v in rng.permutation(n_voters):
                if mode == "fictitious":
                    # belief = a randomly chosen past round, i.e. the accumulated
                    # history of play rather than the current snapshot
                    belief = history[rng.integers(0, len(history))]
                else:
                    belief = ballots
                ballots[v] = grid[step(u, belief, v, grid, poll_size, n_draws, rng)]
            history.append(ballots.copy())
            sue_rounds[r].append(sue(u[None], [ballots.sum(0).argmax()]))
        w = int(ballots.sum(0).argmax())
        ce_last.append(np.nan if cw[i] < 0 else 100.0 * (w == cw[i]))
        appr_last.append(ballots.sum(1).mean())
        uw_last.append(100.0 * (w == utility_winners(u[None])[0]))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{n_elections}", flush=True)
    ce_arr = np.array(ce_last, float)
    per_round = [float(np.mean(x)) for x in sue_rounds]
    return dict(sue_rounds=per_round,
                sue=float(np.mean(per_round[len(per_round) // 2:])),
                ce=float(np.nanmean(ce_arr)), n_ce=int((~np.isnan(ce_arr)).sum()),
                approvals=float(np.mean(appr_last)), uw=float(np.mean(uw_last)))


if __name__ == "__main__":
    for k in (0, 3, 8):
        r = run(n_elections=200, poll_size=k, rounds=5)
        print(f"poll {k}: SUE/round {[round(x,1) for x in r['sue_rounds']]} "
              f"CE {r['ce']:.1f} appr {r['approvals']:.2f}")
