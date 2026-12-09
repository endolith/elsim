"""
Test the claim that *strategic* approval voting elects the Condorcet winner
whenever one exists.

Source: W. D. Smith, "Approval yields Condorcet winners in practice"
(rangevoting.org/AppCW.html, 2006; independently found by Laslier 2006).
The proof assumes voters place their approval threshold *between the two
candidates they believe are in contention* - the approval winner A and the
Condorcet winner C.  A voter must therefore know that the race is A vs C.

This script applies the rule mechanically and reports Condorcet efficiency, to
show how much of the claim rests on that knowledge.

Run:  python examples/strategic_approval_condorcet.py
"""
import numpy as np

from elsim.elections import normal_electorate, normed_dist_utilities
from elsim.methods import condorcet


def electorate(n_voters, n_cands, seed):
    rng = np.random.default_rng(seed)
    v, c = normal_electorate(n_voters, n_cands, dims=2, random_state=rng)
    return normed_dist_utilities(v, c)


def frontrunner_ballots(U):
    """Threshold between the top two by approval support, closer one is 'worse'."""
    honest = (U > U.mean(1, keepdims=True)).astype(int)
    top2 = np.argsort(-honest.sum(0))[:2]
    worse = top2[np.argmin(U[:, top2].mean(0))]
    return (U > U[:, worse][:, None]).astype(int)


def condorcet_winner(U):
    ranks = np.argsort(-U, axis=1)
    try:
        return condorcet(ranks)
    except ValueError:
        return None


if __name__ == "__main__":
    print(f"{'V':>4} {'CE %':>6} {'SUE %':>6}")
    for V in (9, 25, 101):
        hits, sues = [], []
        for seed in range(300):
            U = electorate(V, 5, seed)
            cw = condorcet_winner(U)
            w = frontrunner_ballots(U).sum(0).argmax()
            if cw is not None:
                hits.append(w == cw)
            u_avg = U.mean(0).mean()
            u_ut = U.mean(0).max()
            sues.append(100 * (U[:, w].mean() - u_avg) / (u_ut - u_avg))
        print(f"{V:>4} {100*np.mean(hits):>6.1f} {np.mean(sues):>6.1f}")
