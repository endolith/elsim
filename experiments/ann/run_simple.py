"""
Condition: 9 voters, approval ballots, voters know nothing about the other
voters or about the distribution of their behaviour.

Belief = flat prior over legal ballots (each opponent's ballot uniform over the
32 approval ballots, i.e. i.i.d. coin flips per candidate).  The voter
maximises expected utility by enumerating all 32 ballots.  Ties are resolved
uniformly at random.  This is a one-shot decision, not a dynamic: the belief
does not depend on what anyone actually writes.

Run: python -m experiments.ann.run_simple
"""
import numpy as np

from experiments.ann.harness import make_elections, sue, ce, utility_winners
from experiments.ann.voters import ballot_grid, best_ballot, honest_ballots

N_VOTERS = 9
N_CANDS = 5
BALLOT = "approval"
N_ELECTIONS = 200
N_DRAWS = 4000          # hypothetical opponent profiles per voter
SEED = 20261209


def run(n_elections=N_ELECTIONS, n_voters=N_VOTERS, n_cands=N_CANDS,
        n_draws=N_DRAWS, seed=SEED):
    grid = ballot_grid(n_cands, kind=BALLOT)
    rng = np.random.default_rng(seed)
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)

    rows = []
    for u in U:
        honest = honest_ballots(u, kind=BALLOT)
        played = np.empty_like(honest)
        ties = np.empty(n_voters, dtype=bool)
        for v in range(n_voters):
            prof = (rng.random((n_draws, n_voters - 1, n_cands)) < 0.5).astype(np.int64)
            idx, ties[v] = best_ballot(u[v], prof, grid, rng)
            played[v] = grid[idx]

        rows.append(dict(
            sue_honest=sue(u[None], [honest.sum(0).argmax()]),
            sue_played=sue(u[None], [played.sum(0).argmax()]),
            ce_honest=ce(u[None], [honest.sum(0).argmax()]),
            ce_played=ce(u[None], [played.sum(0).argmax()]),
            uw=utility_winners(u[None])[0] == played.sum(0).argmax(),
            approvals=played.sum(1).mean(),
            approved_favourite=(played[np.arange(n_voters), u.argmax(1)] == 1).mean(),
            util_approved=(u * played).sum(1).sum() / played.sum(),
            util_rejected=(u * (1 - played)).sum(1).sum() / (1 - played).sum(),
            ties=ties.mean(),
        ))
    return rows


if __name__ == "__main__":
    rows = run()
    keys = rows[0].keys()
    print(f"condition: {N_VOTERS} voters, {N_CANDS} candidates, {BALLOT} ballots, "
          f"no information, {N_ELECTIONS} elections, {N_DRAWS} belief draws")
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        print(f"  {k:18s} mean {np.nanmean(vals):7.3f}   sd {np.nanstd(vals):6.3f}")
    print("  (certain: Condorcet cycles; CE restricted to elections that have a CW)")
