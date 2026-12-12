"""
Privileged information during training only.

The method never sees utilities at inference - it gets ballots.  But during
training it carries a second head that must predict the electorate's mean
utility for every candidate.  That is a "read the voters' minds" auxiliary
task: it cannot be used at inference (both heads see only ballots), but it
forces the shared representation to encode what the ballots imply about
preferences, which is exactly the information a strategic profile has hidden.
"""
import numpy as np
import torch
from torch import nn

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, attack, N_VOTERS, N_CANDS
from experiments.ann.attack_baseline import attack_rule, rule_winner


class MultiHead(nn.Module):
    def __init__(self, n_cands, hidden=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_cands, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.winner = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                    nn.Linear(hidden, n_cands))
        self.mind = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_cands))

    def forward(self, x):                      # (E, N, C)
        h = self.phi(x)
        pooled = torch.cat([h.mean(1), h.max(1).values], dim=1)
        return self.winner(pooled), self.mind(pooled)


class Flat(nn.Module):
    """Expose only the winner head, in flattened form, for the attackers."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.view(x.shape[0], N_VOTERS, N_CANDS))[0]


def fit(ballots, y, target, lam, epochs=100, seed=0):
    torch.manual_seed(seed)
    net = MultiHead(ballots.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    X = torch.tensor(ballots, dtype=torch.float32)
    t = torch.tensor(y)
    m = torch.tensor(target, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            w, u = net(X[idx])
            loss = nn.functional.cross_entropy(w, t[idx])
            loss = loss + lam * nn.functional.mse_loss(u, m[idx])
            loss.backward()
            opt.step()
    net.eval()
    return net


def run(lam, n_train=600, n_test=40, rounds=2, epochs=100, seed=1):
    rng = np.random.default_rng(seed)
    U = make_elections(n_train, N_VOTERS, N_CANDS, seed=100 + seed)
    T = make_elections(n_test, N_VOTERS, N_CANDS, seed=200 + seed)
    y = utility_winners(U)
    target = U.mean(1)                                   # per-candidate mean utility

    net = fit(np.stack([honest(u, 'approval') for u in U]), y, target, lam, epochs, seed)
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
        vals = [run(lam, seed=s) for s in (1, 2, 3)]
        print(f"lam={lam}: learned {np.mean(vals):5.1f}  (seeds {np.round(vals,1)})",
              flush=True)
