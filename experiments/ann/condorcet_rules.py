"""
Condorcet-family rules under strategic voting.

Copeland counts pairwise wins; the family also includes rules that use defeat
margins (Minimax), beatpath strength (Schulze), locked pair order (Ranked
Pairs), and hybrid Condorcet-with-fallback (Black = Condorcet else Borda).
Each is attacked to its own fixed point, same protocol as the other rules.
"""
import itertools

import numpy as np

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, N_VOTERS, N_CANDS
from experiments.ann.ranked_rules import attack_fixed
from elsim.methods import borda


def margins(ballots):
    n, c = ballots.shape
    pos = np.argsort(ballots, axis=1)
    m = np.zeros((c, c))
    for a, b in itertools.combinations(range(c), 2):
        w = (pos[:, a] < pos[:, b]).sum()
        m[a, b], m[b, a] = w - (n - w), (n - w) - w
    return m


def condorcet_winner(m):
    c = len(m)
    for a in range(c):
        if all(m[a, b] > 0 for b in range(c) if b != a):
            return a
    return None


def copeland(b):
    m = margins(b)
    return int((m > 0).sum(1).argmax())


def minimax(b):
    m = margins(b)
    return int(m.max(0).argmin())            # smallest worst defeat


def schulze(b):
    m = margins(b)
    p = np.where(m > 0, m, 0).astype(float)
    for k in range(len(m)):
        p = np.maximum(p, np.minimum(p[:, k][:, None], p[k][None, :]))
    return int((p >= p.T).all(1).argmax())


def ranked_pairs(b):
    m = margins(b)
    c = len(m)
    locked = np.zeros((c, c), bool)
    for a, bb in sorted(((a, bb) for a, bb in itertools.combinations(range(c), 2)),
                        key=lambda p: -abs(m[p[0], p[1]])):
        hi, lo = (a, bb) if m[a, bb] > 0 else (bb, a)
        if not locked[lo, hi]:               # would not create a cycle
            locked[hi, lo] = True
    return int((~locked).all(0).argmax())    # unbeaten source (no incoming lock)


def black(b):
    cw = condorcet_winner(margins(b))
    return cw if cw is not None else int(borda(b, tiebreaker='order'))


RULES = {'Copeland': copeland, 'Minimax': minimax, 'Schulze': schulze,
         'Ranked Pairs': ranked_pairs, 'Black': black}

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    U = make_elections(70, N_VOTERS, N_CANDS, seed=33)
    sp = np.array(sorted(itertools.permutations(range(N_CANDS))))
    print('Condorcet family, attacked to their own fixed point (N=11, C=5, 20 elections)')
    for name, rule in RULES.items():
        s = [sue(u[None], [rule(attack_fixed(u, rule, sp, rng))]) for u in U[:20]]
        print(f"  {name:>13}: {np.mean(s):5.1f}", flush=True)
