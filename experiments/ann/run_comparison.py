"""Learned method vs the human rule of the same ballot type, both attacked.

Only the attacked number is reported: once voters are gaming, honest
performance is not the objective.
"""
import numpy as np

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import (encode, honest, predict, attack,
                                            train)
from experiments.ann.attack_baseline import attack_rule, rule_winner

N, C = 11, 5


def compare(kind, n_train=800, n_test=50, epochs=60, seeds=(1, 2)):
    out = []
    for seed in seeds:
        U = make_elections(n_train, N, C, seed=100 + seed)
        T = make_elections(n_test, N, C, seed=200 + seed)
        X = np.stack([encode(honest(u, kind), kind).ravel() for u in U])
        model = train(X, utility_winners(U), epochs=epochs, seed=seed)
        rng = np.random.default_rng(seed)
        learned = np.mean([sue(u[None], [int(predict(model, attack(model, u, kind, rng)[None], kind)[0])])
                           for u in T])
        human = np.mean([sue(u[None], [rule_winner(attack_rule(u, kind, rng), kind)])
                         for u in T])
        out.append((learned, human))
    return np.array(out)


if __name__ == "__main__":
    print(f"{'ballot':>9} {'seed':>5} {'learned':>8} {'human':>7} {'delta':>7}")
    for kind in ('approval', 'ranked'):
        for i, (l, h) in enumerate(compare(kind)):
            print(f"{kind:>9} {i+1:>5} {l:>8.1f} {h:>7.1f} {l-h:>7.1f}", flush=True)
