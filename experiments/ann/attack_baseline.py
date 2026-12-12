"""
Control for the learned method: the natural rule of each ballot type, attacked
with exactly the same optimal voter strategy.  If a learned method is not
better than the plain rule when both are being gamed, 'learn a robust rule' has
not produced anything yet.
"""
import itertools

import numpy as np

from experiments.ann.harness import make_elections, sue
from experiments.ann.learned_method import honest, space, N_VOTERS, N_CANDS


def rule_winner(ballots, kind):
    n_cands = ballots.shape[1]
    if kind in ('approval', 'score'):
        return int(ballots.sum(0).argmax())
    pos = np.argsort(ballots, axis=-1)             # position of each candidate
    return int((n_cands - 1 - pos).sum(0).argmax())


def attack_rule(u, kind, rng):
    ballots = honest(u, kind).copy()
    sp = space(kind, n_cands=u.shape[1])
    for v in range(N_VOTERS):
        batch = np.repeat(ballots[None], len(sp), axis=0)
        batch[:, v] = sp
        if kind in ('approval', 'score'):
            winners = batch.sum(1).argmax(1)
        else:
            pos = np.argsort(batch, axis=-1)
            winners = (N_CANDS - 1 - pos).sum(1).argmax(1)
        util = u[v][winners]
        top = np.flatnonzero(util >= util.max() - 1e-12)
        ballots[v] = sp[top[rng.integers(len(top))]]
    return ballots


if __name__ == "__main__":
    rng = np.random.default_rng(20261209)
    U = make_elections(80, N_VOTERS, N_CANDS, seed=20261210)
    print(f"{'ballot':>9} {'honest rule':>12} {'attacked rule':>14}")
    for kind in ('approval', 'score', 'ranked'):
        h = np.mean([sue(u[None], [rule_winner(honest(u, kind), kind)]) for u in U])
        a = np.mean([sue(u[None], [rule_winner(attack_rule(u, kind, rng), kind)]) for u in U])
        print(f"{kind:>9} {h:>12.1f} {a:>14.1f}", flush=True)
