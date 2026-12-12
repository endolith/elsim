"""
Adversarial co-evolution: method and voters re-optimise against each other.

Each round:
  1. every voter best-responds to the current method (iterated to a fixed point)
  2. those ballots are added to the method's training set
  3. the method is retrained on honest + all attacks seen so far
  4. the result is measured on held-out elections, against a fresh attacker

The reported number is attacked SUE only: once voters game, honest accuracy is
not the objective.  The human rule of the same ballot type is measured the same
way, as the thing to beat.
"""
import numpy as np

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import (encode, honest, predict, attack,
                                            train, N_CANDS, N_VOTERS)
from experiments.ann.attack_baseline import attack_rule, rule_winner


def coevolve(kind, rounds=8, n_train=400, n_adv=200, n_test=40, epochs=40,
             seeds=(1, 2, 3)):
    histories = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        U = make_elections(n_train, N_VOTERS, N_CANDS, seed=100 + seed)
        T = make_elections(n_test, N_VOTERS, N_CANDS, seed=200 + seed)
        y = utility_winners(U)
        X_h = np.stack([encode(honest(u, kind), kind).ravel() for u in U])

        model = train(X_h, y, epochs=epochs, seed=seed)
        rows = []
        for r in range(rounds):
            # (1)+(2) collect attacks against the current method
            Xa = np.stack([encode(attack(model, u, kind, rng), kind).ravel()
                           for u in U[:n_adv]])
            # (3) retrain on everything seen
            X = np.vstack([X_h, Xa]) if r == 0 else np.vstack([X, Xa])
            yy = np.concatenate([y, y[:n_adv]]) if r == 0 else np.concatenate([yy, y[:n_adv]])
            model = train(X, yy, epochs=epochs, seed=seed)
            # (4) evaluate against a fresh attacker
            rows.append(np.mean([sue(u[None], [int(predict(model, attack(model, u, kind, rng)[None], kind)[0])])
                                 for u in T]))
        histories.append(rows)
    hist = np.array(histories)
    human = np.mean([sue(u[None], [rule_winner(attack_rule(u, kind, np.random.default_rng(0)), kind)])
                     for u in T])
    return hist, human


if __name__ == "__main__":
    for kind in ('approval', 'ranked'):
        hist, human = coevolve(kind)
        mean = hist.mean(0)
        print(f"{kind}: human rule at its fixed point = {human:.1f}")
        print("  round  " + " ".join(f"{i:5d}" for i in range(len(mean))))
        print("  SUE    " + " ".join(f"{v:5.1f}" for v in mean), flush=True)
