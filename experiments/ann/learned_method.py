"""
Stage 4: a learned aggregation rule, under an optimal attacker.

Ballot type is a condition: it defines what information the method receives.
For each condition we learn a map ballots -> utilitarian winner, then let every
voter search their *entire* ballot space for the ballot that gets their
preferred candidate elected according to the deployed model.  The attacker is
therefore optimal for the model, which is the strongest form the spec's
"voters distort to make their own candidate win" can take.

Then the two are retrained against each other: method on honest + attacked
ballots, attacker re-solved against the new method, until the numbers stop
moving.  What survives that loop is the measure of how much utilitarian signal
a ballot type preserves when it is being gamed.
"""
import itertools

import numpy as np
import torch
from torch import nn

from experiments.ann.core import ballot_grid
from experiments.ann.harness import make_elections, sue, utility_winners
from elsim.strategies import (approval_optimal, honest_normed_scores,
                              honest_rankings)

N_VOTERS, N_CANDS = 11, 5


def encode(ballots, kind):
    """Ballots (N, C) -> feature vector, one row per election when flattened.

    Ranked ballots become a pairwise 'a above b' matrix: rank positions are
    ordinal, and a linear layer cannot use them as numbers, which is why the
    earlier encoding scored 48 % while Borda scored 96 % on the same elections.
    """
    if kind == 'approval':
        return ballots.astype(np.float32)
    if kind == 'score':
        return ballots.astype(np.float32) / 5.0
    pos = np.argsort(ballots, axis=-1)        # pos[c] = position of candidate c
    pairwise = pos[..., :, None] < pos[..., None, :]        # (N, C, C) per voter
    return pairwise.astype(np.float32).reshape(*ballots.shape[:-1], -1)


def space(kind, n_cands=N_CANDS):
    if kind == 'approval':
        return ballot_grid(n_cands, kind='approval')
    if kind == 'score':
        return ballot_grid(n_cands, kind='score')
    return np.array(sorted(itertools.permutations(range(n_cands))))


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


def train(X, y, epochs=20, seed=0):
    torch.manual_seed(seed)
    model = Net(X.shape[1], int(y.max()) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(X), torch.tensor(y)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


def predict(model, batch, kind):
    X = torch.tensor(encode(batch, kind).reshape(len(batch), -1))
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def attack(model, u, kind, rng, sweeps=4):
    """Every voter picks the best ballot in their whole space, given the model.

    Sweeps repeat until no voter wants to move, so the result is a fixed point:
    a single pass leaves early voters responding to ballots that later voters
    have since changed.
    """
    ballots = honest(u, kind).copy()
    sp = space(kind, n_cands=u.shape[1])
    lookup = {tuple(row): i for i, row in enumerate(sp)}
    for _ in range(sweeps):
        changed = False
        for v in range(len(u)):
            batch = np.repeat(ballots[None], len(sp), axis=0)
            batch[:, v] = sp
            util = u[v][predict(model, batch, kind)]
            current = util[lookup[tuple(ballots[v])]]
            # only move on a strict improvement, so the sweep cannot cycle
            if util.max() > current + 1e-12:
                ballots[v] = sp[int(util.argmax())]
                changed = True
        if not changed:
            break
    return ballots


def coevolve(kind, rounds=3, n_train=800, n_adv=80, n_test=80, epochs=60, seed=20261209):
    rng = np.random.default_rng(seed)
    U_tr = make_elections(n_train, N_VOTERS, N_CANDS, seed=seed)
    U_te = make_elections(n_test, N_VOTERS, N_CANDS, seed=seed + 1)
    y_tr, y_te = utility_winners(U_tr), utility_winners(U_te)
    X_h = np.stack([encode(honest(u, kind), kind).ravel() for u in U_tr])

    model = train(X_h, y_tr, epochs=epochs)
    rows, Xa_all = [], []
    for r in range(rounds + 1):
        if r:
            Xa = np.stack([encode(attack(model, u, kind, rng), kind).ravel()
                           for u in U_tr[:n_adv]])
            Xa_all.append(Xa)                     # accumulate, do not replace
            model = train(np.vstack([X_h] + Xa_all),
                          np.concatenate([y_tr] + [y_tr[:n_adv]] * len(Xa_all)),
                          epochs=epochs)
        honest_sue, attacked_sue = [], []
        for u in U_te:
            honest_sue.append(sue(u[None], [predict(model, honest(u, kind)[None], kind)[0]]))
            attacked_sue.append(sue(u[None], [predict(model, attack(model, u, kind, rng)[None], kind)[0]]))
        rows.append((np.mean(honest_sue), np.mean(attacked_sue)))
        print(f"  {kind:>9} round {r}: honest {rows[-1][0]:5.1f}  attacked {rows[-1][1]:5.1f}",
              flush=True)
    return rows


if __name__ == "__main__":
    for kind in ('approval', 'score', 'ranked'):
        coevolve(kind)
