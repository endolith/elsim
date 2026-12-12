"""
A learned scoring-rule family, not a free-form network.

Each voter contributes a score to each candidate through one shared scoring
function h(ballot, candidate); scores are summed over voters and the top
candidate wins.  This family contains approval counting (h = whether the voter
approved that candidate) and Borda (h = the voter's rank points) as special
cases, so a search inside it can only match or beat them in-sample, and the
learned h is inspectable.
"""
import numpy as np
import torch
from torch import nn

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, attack, N_VOTERS, N_CANDS


class ScoringRule(nn.Module):
    def __init__(self, n_cands, hidden=64):
        super().__init__()
        self.eye = torch.eye(n_cands)
        self.h = nn.Sequential(nn.Linear(2 * n_cands, hidden), nn.ReLU(),
                               nn.Linear(hidden, hidden), nn.ReLU(),
                               nn.Linear(hidden, 1))
        self.mind = nn.Linear(n_cands, n_cands)     # auxiliary head, train only

    def forward(self, x):                      # (E, N, C) -> (E, C)
        e, n, c = x.shape
        ballot = x.unsqueeze(2).expand(e, n, c, c)          # ballot per candidate
        onehot = self.eye.expand(e, n, c, c)
        inp = torch.cat([ballot, onehot], dim=-1)           # (E, N, C, 2C)
        scores = self.h(inp).squeeze(-1).sum(1)
        return scores, self.mind(scores)


class Flat(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.view(x.shape[0], N_VOTERS, N_CANDS))[0]


def fit(ballots, y, target, lam, epochs=100, seed=0):
    torch.manual_seed(seed)
    net = ScoringRule(ballots.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    X, t = torch.tensor(ballots, dtype=torch.float32), torch.tensor(y)
    m = torch.tensor(target, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            w, u = net(X[idx])
            loss = nn.functional.cross_entropy(w, t[idx])
            loss = loss + lam * nn.functional.mse_loss(u, m[idx])
            loss.backward()
            opt.step()
    net.eval()
    return net


def run(n_train=600, n_test=40, rounds=2, epochs=100, seed=1, lam=1.0):
    rng = np.random.default_rng(seed)
    U = make_elections(n_train, N_VOTERS, N_CANDS, seed=100 + seed)
    T = make_elections(n_test, N_VOTERS, N_CANDS, seed=200 + seed)
    y = utility_winners(U)
    target = U.mean(1)
    net = fit(np.stack([honest(u, 'approval') for u in U]), y, target, lam,
              epochs, seed)
    for _ in range(rounds):
        flat = Flat(net)
        net = fit(np.stack([attack(flat, u, 'approval', rng) for u in U]), y,
                  target, lam, epochs, seed)
    model = Flat(net)
    from experiments.ann.learned_method import predict
    s = [sue(u[None], [int(predict(model, attack(model, u, 'approval', rng)[None],
                                   'approval')[0])]) for u in T]
    return float(np.mean(s))


if __name__ == "__main__":
    for lam in (0.0, 1.0):
        v = [run(seed=s, lam=lam) for s in (1, 2, 3)]
        print(f"scoring rule lam={lam}: {np.mean(v):5.1f}  (seeds {np.round(v,1)})",
              flush=True)
