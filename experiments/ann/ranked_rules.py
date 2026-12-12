"""
Ranked ballots: a representative sample of human-invented rules, each attacked to
its own fixed point, against a learned method under the same attack.

Human rules tested: plurality, IRV, Borda, Copeland (pairwise wins), and
approval-from-rankings (approve the top half).  The learned method sees the same
rankings encoded as pairwise comparisons.
"""
import itertools

import numpy as np
import torch
from torch import nn

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, attack, N_VOTERS, N_CANDS
from elsim.methods import borda, fptp, irv


def copeland(ballots):
    n, c = ballots.shape
    pos = np.argsort(ballots, axis=1)
    wins = np.zeros(c)
    for a, b in itertools.combinations(range(c), 2):
        a_above = (pos[:, a] < pos[:, b]).sum()
        wins[a if a_above * 2 > n else b] += 1
    return int(wins.argmax())


def top_k_approval(k):
    """Approve the top k of the ranking: the ranked-to-approval family.

    k is explicit rather than 'half': with C = 5, C/2 = 2.5 and `pos < C/2`
    approves three candidates, not two, which silently changes the rule.
    """
    def rule(ballots):
        pos = np.argsort(ballots, axis=1)
        return int((pos < k).sum(0).argmax())
    return rule


# Literature rules only: these are the baselines a learned rule must beat.
RULES = {
    'plurality': lambda b: fptp(b, tiebreaker='order'),
    'IRV': lambda b: irv(b, tiebreaker='order'),
    'Borda': lambda b: borda(b, tiebreaker='order'),
    'Copeland': copeland,
}

# Engineered references, not human-invented voting systems: kept separate so
# they are never quoted as peers of Borda.
ENGINEERED = {
    'top-2': top_k_approval(2),
    'top-3': top_k_approval(3),
}


def attack_fixed(u, rule, sp, rng, sweeps=4):
    ballots = honest(u, 'ranked').copy()
    lookup = {tuple(r): i for i, r in enumerate(sp)}
    for _ in range(sweeps):
        changed = False
        for v in range(len(u)):
            batch = np.repeat(ballots[None], len(sp), axis=0)
            batch[:, v] = sp
            wins = np.array([rule(b) for b in batch])
            wins = np.where(wins is None, -1, wins).astype(int)
            util = u[v][wins]
            if util.max() > util[lookup[tuple(ballots[v])]] + 1e-12:
                ballots[v] = sp[int(util.argmax())]
                changed = True
        if not changed:
            break
    return ballots


def evaluate(rng, U, n_test=25):
    T = U[:n_test]
    sp = np.array(sorted(itertools.permutations(range(N_CANDS))))
    out = {}
    for group in (RULES, ENGINEERED):
        for name, rule in group.items():
            s = [sue(u[None], [rule(attack_fixed(u, rule, sp, rng))]) for u in T]
            out[name] = float(np.mean(s))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    U = make_elections(60, N_VOTERS, N_CANDS, seed=33)
    print('ranked ballots, N=11, C=5, each rule attacked to a fixed point')
    res = evaluate(rng, U)
    print("  literature rules (the baseline):")
    for k in RULES:
        print(f"    {k:>9}: {res[k]:5.1f}", flush=True)
    print("  engineered references (not voting systems):")
    for k in ENGINEERED:
        print(f"    {k:>9}: {res[k]:5.1f}", flush=True)
