"""
Stage 4: a learned aggregation rule, and voters who attack it.

The questions this answers are the project's, not a baseline's:

* Can a network recover the utilitarian winner from ballots that voters have
  distorted to elect their own candidate?
* Does a richer ballot type help it or hurt it?  More expressive ballots give
  the method more to work with *and* more to distort - which way it nets out is
  the empirical question, and it can only be answered with a learned method.

Ballot types are conditions: approval (2**C ballots), score 0-5, full rankings.
The method is trained on honest ballots and then attacked: each voter searches
their own ballot space for the ballot that gets their preferred candidate
elected, as judged by the trained model itself.
"""
import numpy as np
import torch
from torch import nn

from experiments.ann.core import ballot_grid
from experiments.ann.harness import make_elections, sue, utility_winners
from elsim.strategies import (approval_optimal, honest_normed_scores,
                              honest_rankings)

N_VOTERS, N_CANDS = 11, 5
BALLOT_KINDS = ('approval', 'score', 'ranked')


def encode(ballots, kind):
    if kind == 'approval':
        return ballots.astype(np.float32)
    if kind == 'score':
        return (ballots.astype(np.float32) / 5.0)
    return ballots.astype(np.float32) / (N_CANDS - 1)          # rank positions


def ballot_space(kind, rng, limit=512):
    if kind == 'approval':
        return ballot_grid(N_CANDS, kind='approval')
    if kind == 'score':
        g = ballot_grid(N_CANDS, kind='score')                 # 7776 balls
        if len(g) > limit:                                     # subsample search
            g = g[rng.choice(len(g), size=limit, replace=False)]
        return g
    rng2 = np.random.default_rng(0)
    import itertools
    return np.array(sorted(itertools.permutations(range(N_CANDS))))


def honest(u, kind):
    if kind == 'approval':
        return approval_optimal(u)
    if kind == 'score':
        return np.rint(honest_normed_scores(u, max_score=5)).astype(np.int64)
    return honest_rankings(u).astype(np.int64)


class Net(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_features, 256), nn.ReLU(),
                                  nn.Linear(256, 128), nn.ReLU(),
                                  nn.Linear(128, n_classes))

    def forward(self, x):
        return self.body(x)


def train(X, y, epochs=25, seed=0):
    torch.manual_seed(seed)
    model = Net(X.shape[1], int(y.max()) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(X), torch.tensor(y)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict(model, ballots_batch, kind):
    """ballots_batch: (E, N, C) -> (E,) predicted winners."""
    X = torch.tensor(encode(ballots_batch, kind).reshape(len(ballots_batch), -1))
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def attack(model, u, kind, space, rng):
    """Each voter picks the ballot that gets their preferred candidate elected."""
    ballots = honest(u, kind).copy()
    for v in range(N_VOTERS):
        batch = np.repeat(ballots[None], len(space), axis=0)
        batch[:, v] = space
        pred = predict(model, batch, kind)
        best = int(np.argmax(u[v][pred]))
        ballots[v] = space[best]
    return ballots


def main(n_train=1500, n_test=300, seed=20261209):
    rng = np.random.default_rng(seed)
    U_tr = make_elections(n_train, N_VOTERS, N_CANDS, seed=seed)
    U_te = make_elections(n_test, N_VOTERS, N_CANDS, seed=seed + 1)
    y_tr = utility_winners(U_tr)
    y_te = utility_winners(U_te)
    print(f"{'ballot':>9} {'SUE honest':>11} {'SUE attacked':>13} {'attack cost':>12}")
    for kind in BALLOT_KINDS:
        X = np.stack([encode(honest(u, kind), kind).ravel() for u in U_tr])
        model = train(X, y_tr)
        space = ballot_space(kind, rng)
        honest_sue, attacked_sue = [], []
        for u in U_te:
            b = honest(u, kind)
            w = predict(model, b[None], kind)[0]
            honest_sue.append(sue(u[None], [w]))
            ba = attack(model, u, kind, space, rng)
            wa = predict(model, ba[None], kind)[0]
            attacked_sue.append(sue(u[None], [wa]))
        print(f"{kind:>9} {np.mean(honest_sue):>11.1f} {np.mean(attacked_sue):>13.1f} "
              f"{np.mean(honest_sue)-np.mean(attacked_sue):>12.1f}")


if __name__ == "__main__":
    main()


def adversarial_train(n_train=1500, n_adv=300, n_test=300, rounds=2, seed=20261209):
    """Train, attack, retrain on the attacks, then test on fresh attacks."""
    rng = np.random.default_rng(seed)
    U_tr = make_elections(n_train, N_VOTERS, N_CANDS, seed=seed)
    U_te = make_elections(n_test, N_VOTERS, N_CANDS, seed=seed + 1)
    y_tr = utility_winners(U_tr)
    print(f"{'ballot':>9} {'naive':>7} {'round 1':>8} {'round 2':>8}")
    for kind in BALLOT_KINDS:
        space = ballot_space(kind, rng)
        X_h = np.stack([encode(honest(u, kind), kind).ravel() for u in U_tr])
        model = train(X_h, y_tr)
        scores = []
        for r in range(rounds + 1):
            if r:
                Xa = np.stack([encode(attack(model, u, kind, space, rng), kind).ravel()
                               for u in U_tr[:n_adv]])
                model = train(np.vstack([X_h[:n_adv], Xa]),
                              np.concatenate([y_tr[:n_adv], y_tr[:n_adv]]))
            s = [sue(u[None], [predict(model, attack(model, u, kind, space, rng)[None], kind)[0]])
                 for u in U_te]
            scores.append(np.mean(s))
        print(f"{kind:>9} {scores[0]:>7.1f} {scores[1]:>8.1f} {scores[2]:>8.1f}")
