"""
Reproduce two claims from W. D. Smith, "How many candidates should a voter
approve?" (rangevoting.org/HowManyApprove.html, 2022):

1. The optimal approval threshold is **the expected utility of the winner**:
   approve every candidate you like better than the winner you expect.
2. In a large random election the number of approvals per ballot is **a little
   below C/2**, not far below.

Model: the "no information" voter.  Opponents' ballots are i.i.d. uniform over
the 2**C approval ballots, so each candidate's opponent total is
Binomial(V-1, 1/2); the voter evaluates every ballot against many such
profiles and takes the one maximising expected utility.

The interesting part is that the optimal *number* of approvals is not a free
parameter - it falls out of the utility-maximisation, and it lands just under
C/2, as Smith argues.

Run:  python examples/strategic_approval_threshold.py
"""
import numpy as np

from elsim.strategies import approval_optimal


def ballots(C):
    return np.array([[int(b) for b in format(i, f'0{C}b')] for i in range(2 ** C)])


def run(C, V=999, n_voters=200, n_draws=500, seed=0):
    rng = np.random.default_rng(seed)
    grid = ballots(C)
    totals = rng.binomial(V - 1, 0.5, size=(n_draws, C))          # opponents
    winners = (totals[:, None, :] + grid[None, :, :]).argmax(2)   # (D, B)
    U = rng.random((n_voters, C))                                 # voter utilities
    util = U[:, winners].mean(1)                                  # (V, B)
    best = np.array([grid[np.flatnonzero(r >= r.max() - 1e-12)[0]] for r in util])

    # claim 1: the chosen ballot approves exactly the candidates above the
    # expected utility of the winner (computed without the voter's own ballot)
    expected_winner_utility = U[:, totals.argmax(1)].mean(1)      # (n_voters,)
    threshold = (U > expected_winner_utility[:, None]).astype(int)
    weights = 2 ** np.arange(C - 1, -1, -1)                       # grid index
    thr_idx = threshold @ weights
    # how much expected utility does the threshold rule give up?
    gap = util.max(1) - util[np.arange(n_voters), thr_idx]
    # does the optimal ballot have the same *number* of approvals?
    same_count = np.mean(best.sum(1) == threshold.sum(1))
    return best.sum(1).mean(), gap.mean(), same_count


if __name__ == "__main__":
    print(f"{'C':>2} {'approvals':>10} {'C/2':>5} {'threshold rule costs':>21} "
          f"{'same count':>11}")
    for C in (3, 5, 7, 9):
        a, gap, same = run(C)
        print(f"{C:>2} {a:>10.2f} {C/2:>5.1f} {1e3*gap:>18.1f} e-3 "
              f"{100*same:>9.0f}%")
