"""
A learned, interpretable scoring rule over pairwise margins.

Approval counting uses only each candidate's approval total.  The same ballots
also carry pairwise information: how many voters approve a but not b.  A linear
rule over those margins is interpretable (one weight per ordered pair) and can
express Condorcet-like aggregation, so it is the natural candidate for a
learned system that beats the plain count under strategic voting.
"""
import itertools

import numpy as np
import torch
from torch import nn

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, attack, N_VOTERS, N_CANDS
from experiments.ann.attack_baseline import attack_rule, rule_winner

PAIRS = list(itertools.combinations(range(N_CANDS), 2))


def margins(ballots):
    """(N, C) approval ballots -> (len(PAIRS),) margin vector."""
    b = ballots.astype(np.float32)
    out = []
    for a, c in PAIRS:
        out.append((b[:, a] * (1 - b[:, c])).sum() - (b[:, c] * (1 - b[:, a])).sum())
    return np.array(out, dtype=np.float32)


def margin_scores(m, weights):
    """Margins -> per-candidate score, using a weight per ordered pair."""
    scores = np.zeros(N_CANDS)
    for w, (a, c) in zip(weights, PAIRS):
        scores[a] += w * m[PAIRS.index((a, c))]
        scores[c] -= w * m[PAIRS.index((a, c))]
    return scores


class MarginNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(len(PAIRS), N_CANDS, bias=False)

    def forward(self, m):
        return self.w(m)


class FlatMargin(nn.Module):
    """Adapter: shared attack code flattens ballots; margins are computed here."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        b = x.view(x.shape[0], N_VOTERS, N_CANDS)
        cols = []
        for a, c in PAIRS:
            cols.append((b[:, :, a] * (1 - b[:, :, c])).sum(1)
                        - (b[:, :, c] * (1 - b[:, :, a])).sum(1))
        return self.net(torch.stack(cols, 1))


def fit(ballots, y, epochs=300, seed=0):
    torch.manual_seed(seed)
    model = MarginNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    X = torch.tensor(np.stack([margins(b) for b in ballots]))
    t = torch.tensor(y)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.cross_entropy(model(X), t).backward()
        opt.step()
    model.eval()
    return model


def winner(model, ballots):
    with torch.no_grad():
        m = torch.tensor(margins(ballots)[None])
        return int(model(m).argmax(1))


if __name__ == "__main__":
    import time
    t0 = time.time()
    rng = np.random.default_rng(1)
    U = make_elections(2000, N_VOTERS, N_CANDS, seed=101)
    T = make_elections(50, N_VOTERS, N_CANDS, seed=201)
    y = utility_winners(U)
    net = fit(np.stack([honest(u, 'approval') for u in U]), y)
    for _ in range(2):                      # adversarial rounds
        attacked = np.stack([attack(FlatMargin(net), u, 'approval', rng) for u in U])
        net = fit(attacked, y)
    model = FlatMargin(net)
    from experiments.ann.learned_method import predict as flat_predict
    s = [sue(u[None], [int(flat_predict(model, attack(model, u, 'approval', rng)[None], 'approval')[0])]) for u in T]
    r = [sue(u[None], [rule_winner(attack_rule(u, 'approval', rng), 'approval')]) for u in T]
    print(f"margin rule SUE {np.mean(s):.1f}   approval count SUE {np.mean(r):.1f}  "
          f"({time.time()-t0:.0f}s)")
