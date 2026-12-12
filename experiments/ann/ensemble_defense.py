"""
Can a randomized method resist a white-box attacker?

An ensemble of networks, each trained on a bootstrap sample, whose averaged
prediction is the method.  The attacker still sees the whole ensemble (white
box), but the averaged decision boundary is less sharply shaped than a single
network's, which is the cheap version of the standard defense.
"""
import numpy as np
import torch

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import (N_VOTERS, N_CANDS, encode, honest,
                                            space, train)


def ensemble_predict(models, batch, kind):
    X = torch.tensor(encode(batch, kind).reshape(len(batch), -1))
    with torch.no_grad():
        probs = sum(torch.softmax(m(X), 1) for m in models) / len(models)
    return probs.argmax(1).numpy()


def attack(model_predict, u, kind, sp, rng):
    ballots = honest(u, kind).copy()
    for v in range(N_VOTERS):
        batch = np.repeat(ballots[None], len(sp), axis=0)
        batch[:, v] = sp
        util = u[v][model_predict(batch)]
        top = np.flatnonzero(util >= util.max() - 1e-12)
        ballots[v] = sp[top[rng.integers(len(top))]]
    return ballots


def run(kind, n_train=800, n_test=40, k_models=5, epochs=60, seed=20261209):
    rng = np.random.default_rng(seed)
    U = make_elections(n_train, N_VOTERS, N_CANDS, seed=seed)
    T = make_elections(n_test, N_VOTERS, N_CANDS, seed=seed + 1)
    y = utility_winners(U)
    X = np.stack([encode(honest(u, kind), kind).ravel() for u in U])
    sp = space(kind)

    singles = [train(X, y, epochs=epochs, seed=s) for s in range(3)]
    boot = []
    for s in range(k_models):
        idx = np.random.default_rng(s).integers(0, len(X), len(X))
        boot.append(train(X[idx], y[idx], epochs=epochs, seed=100 + s))

    def single_predict(batch):
        Xb = torch.tensor(encode(batch, kind).reshape(len(batch), -1))
        with torch.no_grad():
            return singles[0](Xb).argmax(1).numpy()

    def ens_predict(batch):
        return ensemble_predict(boot, batch, kind)

    out = {}
    for name, fn in (('single', single_predict), ('ensemble', ens_predict)):
        h = np.mean([sue(u[None], [int(fn(honest(u, kind)[None])[0])]) for u in T])
        a = np.mean([sue(u[None], [int(fn(attack(fn, u, kind, sp, rng)[None])[0])])
                     for u in T])
        out[name] = (h, a)
    return out


if __name__ == "__main__":
    print(f"{'ballot':>9} {'single h/a':>14} {'ensemble h/a':>16}")
    for kind in ('approval', 'score', 'ranked'):
        r = run(kind)
        print(f"{kind:>9} {r['single'][0]:6.1f}/{r['single'][1]:5.1f}   "
              f"{r['ensemble'][0]:6.1f}/{r['ensemble'][1]:5.1f}", flush=True)
