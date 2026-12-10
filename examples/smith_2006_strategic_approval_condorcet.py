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
most approval support as the contenders, and have each voter approve their
preferred one plus everyone they like at least as much (``frontrunner_ballots``
in ``elsim.strategies``).  Condorcet efficiency comes close to the claim, 92 to
98 %, but does not quite reach 100 %, because the two favourites by approval
support need not be A and C.  Giving voters that knowledge is the missing
ingredient, not a flaw in the proof.

Typical result with 300 elections per row (2-D normal spatial electorate, 5
candidates), Condorcet-eligible elections only:

|   V |   Condorcet efficiency % |   SUE % |
|----:|-------------------------:|--------:|
|   9 |                    91.9  |    95.3 |
|  25 |                    94.3  |    94.2 |
| 101 |                    97.6  |    97.5 |

SUE = social utility efficiency (100 % = always the utilitarian winner).
"""
import numpy as np
from tabulate import tabulate

from elsim.elections import normal_electorate, normed_dist_utilities
from elsim.methods import condorcet
from elsim.strategies import frontrunner_ballots

V_LIST = (9, 25, 101)
N_CANDS = 5
N_ELECTIONS = 300


def electorate(n_voters, seed):
    rng = np.random.default_rng(seed)
    v, c = normal_electorate(n_voters, N_CANDS, dims=2, random_state=rng)
    return normed_dist_utilities(v, c)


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
