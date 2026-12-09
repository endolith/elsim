"""
Reproduce: "How many candidates should a voter approve?"

Smith, Warren D. (2022). "How many candidates should a voter approve?"
https://www.rangevoting.org/HowManyApprove.html

Two claims from that page are tested here.

1. The optimal approval threshold is the *expected utility of the winner*:
   approve every candidate you like better than the winner you expect.
2. In a large random election the number of approvals per ballot is a little
   below C/2 - not far below, and not exactly C/2.

Model: a voter with no information.  Opponents' ballots are i.i.d. uniform over
the 2**C approval ballots, so each candidate's opponent total is
Binomial(V-1, 1/2).  The voter evaluates every one of the 2**C ballots against
many such hypothetical profiles and takes the one with the highest expected
utility.  No behavioural rule is assumed: the number of approvals is whatever
maximises expected utility, and the comparison columns measure how much that
differs from the threshold rule of claim 1.

Typical result with n_draws = 500, n_voters = 200, seed = 0:

|   C |   approvals |   C/2 |   threshold rule costs (1e-4) |   same count % |
|----:|------------:|------:|------------------------------:|---------------:|
|   3 |        1.48 |   1.5 |                          1.50 |           84.0 |
|   5 |        2.44 |   2.5 |                          4.11 |           71.0 |
|   7 |        3.51 |   3.5 |                          4.84 |           59.0 |
|   9 |        4.39 |   4.5 |                          6.71 |           42.5 |

"same count" is the share of voters for whom the optimal ballot has as many
approvals as the threshold rule's ballot; the low figure at C = 9 is not a
disagreement about much - the expected utility lost by using the threshold rule
is a few ten-thousandths of a utility unit, so the optimal ballots are a
near-tied family at large C.
"""
import numpy as np
from tabulate import tabulate

C_LIST = (3, 5, 7, 9)
V = 999
N_VOTERS = 200
N_DRAWS = 500
SEED = 0


def ballots(n_cands):
    """Every approval ballot, shape (2**n_cands, n_cands)."""
    return np.array([[int(b) for b in format(i, f'0{n_cands}b')]
                     for i in range(2 ** n_cands)])


def run(n_cands, rng):
    grid = ballots(n_cands)

    # Opponent totals: each of V-1 voters approves each candidate w.p. 1/2
    totals = rng.binomial(V - 1, 0.5, size=(N_DRAWS, n_cands))
    # winner of every hypothetical ballot against every opponent draw
    winners = (totals[:, None, :] + grid[None, :, :]).argmax(2)

    utilities = rng.random((N_VOTERS, n_cands))
    # (voters, ballots): expected utility of each ballot
    expected = utilities[:, winners].mean(1)

    best = np.array([grid[np.flatnonzero(row >= row.max() - 1e-12)[0]]
                     for row in expected])

    # Claim 1: threshold at the expected utility of the winner
    # (the voter's own ballot is excluded)
    expected_winner_utility = utilities[:, totals.argmax(1)].mean(1)
    threshold = (utilities > expected_winner_utility[:, None]).astype(int)
    weights = 2 ** np.arange(n_cands - 1, -1, -1)                 # grid index
    thr_index = threshold @ weights
    cost = expected.max(1) - expected[np.arange(N_VOTERS), thr_index]

    same_count = np.mean(best.sum(1) == threshold.sum(1))
    return best.sum(1).mean(), cost.mean(), same_count


rng = np.random.default_rng(SEED)
approvals, cost_1e4, same = [], [], []
for n_cands in C_LIST:
    a, c, s = run(n_cands, rng)
    approvals.append(a)
    cost_1e4.append(10000 * c)
    same.append(100 * s)

table = {'approvals': np.array(approvals),
         'C/2': np.array(C_LIST) / 2,
         'threshold rule costs (1e-4)': np.array(cost_1e4),
         'same count %': np.array(same)}

print(tabulate(table, 'keys', showindex=C_LIST, tablefmt='pipe',
               floatfmt='.2f'))
