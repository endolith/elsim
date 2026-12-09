"""
Reproduce (and qualify): "Approval yields Condorcet winners in practice".

Smith, Warren D. (2006). "Approval yields Condorcet winners in practice".
https://www.rangevoting.org/AppCW.html

The same result was found independently by Jean-Francois Laslier (2006): that
strategic approval voting elects the Condorcet winner whenever one exists.

The argument is short and sound: if the approval winner A and the Condorcet
winner C differ, every strategic voter places their threshold between A and C,
and since C beats A pairwise, more voters prefer C to A than the reverse, so C
is approved more often than A - a contradiction.  The premise is that voters
place the threshold **between A and C**, i.e. that they know the contest is
between those two candidates.

This script applies the rule mechanically: take the two candidates with the
most approval support, place the threshold above the worse of them (by mean
utility), and see whether the Condorcet winner wins.  Condorcet efficiency
lands well short of 100 %, because the top two by approval support need not be
A and C.  Giving voters that knowledge is the missing ingredient, not a flaw in
the proof.

Typical result with 300 elections per row (2-D normal spatial electorate, 5
candidates), Condorcet-eligible elections only:

|   V |   Condorcet efficiency % |   SUE % |
|----:|-------------------------:|--------:|
|   9 |                    81.6  |    90.9 |
|  25 |                    78.4  |    96.9 |
| 101 |                    88.2  |    98.8 |

SUE = social utility efficiency (100 % = always the utilitarian winner).
"""
import numpy as np
from tabulate import tabulate

from elsim.elections import normal_electorate, normed_dist_utilities
from elsim.methods import condorcet

V_LIST = (9, 25, 101)
N_CANDS = 5
N_ELECTIONS = 300


def electorate(n_voters, seed):
    rng = np.random.default_rng(seed)
    v, c = normal_electorate(n_voters, N_CANDS, dims=2, random_state=rng)
    return normed_dist_utilities(v, c)


def frontrunner_ballots(utilities):
    """Approve everything better than the worse of the two approval leaders."""
    honest = (utilities > utilities.mean(1, keepdims=True)).astype(int)
    top_two = np.argsort(-honest.sum(0))[:2]
    worse = top_two[np.argmin(utilities[:, top_two].mean(0))]
    return (utilities > utilities[:, worse][:, None]).astype(int)


ce, sue = [], []
for n_voters in V_LIST:
    hits, efficiencies = [], []
    for seed in range(N_ELECTIONS):
        utilities = electorate(n_voters, seed)
        winner = frontrunner_ballots(utilities).sum(0).argmax()

        cw = condorcet(np.argsort(-utilities, axis=1))
        if cw is not None:
            hits.append(winner == cw)

        u_avg = utilities.mean(0).mean()
        u_utilitarian = utilities.mean(0).max()
        efficiencies.append(100 * (utilities[:, winner].mean() - u_avg)
                            / (u_utilitarian - u_avg))
    ce.append(100 * np.mean(hits))
    sue.append(np.mean(efficiencies))

table = {'Condorcet efficiency %': np.array(ce), 'SUE %': np.array(sue)}

print(tabulate(table, 'keys', showindex=V_LIST, tablefmt='pipe',
               floatfmt='.1f'))
