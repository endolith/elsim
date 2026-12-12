"""
Permutation-invariant method network.

The flattened MLP must learn from ~3000 examples that voters are interchangeable
and that summation is the right aggregation, and it fails (52 % accuracy against
the plain rule's 77 %).  A DeepSets architecture encodes each voter's ballot,
pools across voters, and only then scores candidates, so the symmetric structure
is built in rather than learned from data.
"""
import numpy as np
import torch
from torch import nn

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, attack, N_VOTERS, N_CANDS
from experiments.ann.attack_baseline import attack_rule, rule_winner


class DeepSets(nn.Module):
    def __init__(self, n_cands, hidden=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_cands, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_cands))

    def forward(self, x):                      # (batch, voters, cands)
        h = self.phi(x)
        pooled = torch.cat([h.mean(1), h.max(1).values], dim=1)
        return self.rho(pooled)


class Flat(nn.Module):
    """Adapter so the shared attack code (which flattens ballots) can use it."""

    def __init__(self, net, n_voters, n_cands):
        super().__init__()
        self.net, self.n_voters, self.n_cands = net, n_voters, n_cands

    def forward(self, x):
        return self.net(x.view(-1, self.n_voters, self.n_cands))


def fit(ballots, y, epochs=60, seed=0):
    torch.manual_seed(seed)
    model = DeepSets(ballots.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, t = torch.tensor(ballots, dtype=torch.float32), torch.tensor(y)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            nn.functional.cross_entropy(model(X[idx]), t[idx]).backward()
            opt.step()
    model.eval()
    return model


def predict(model, batches):
    with torch.no_grad():
        return model(torch.tensor(batches, dtype=torch.float32)).argmax(1).numpy()


def run(kind='approval', n_train=3000, n_test=60, rounds=2, epochs=60, seed=1):
    rng = np.random.default_rng(seed)
    U = make_elections(n_train, N_VOTERS, N_CANDS, seed=100 + seed)
    T = make_elections(n_test, N_VOTERS, N_CANDS, seed=200 + seed)
    y = utility_winners(U)
    net = fit(np.stack([honest(u, kind) for u in U]), y, epochs=epochs, seed=seed)
    for _ in range(rounds):
        flat = Flat(net, N_VOTERS, N_CANDS)
        net = fit(np.stack([attack(flat, u, kind, rng) for u in U]), y,
                  epochs=epochs, seed=seed)
    net.eval()
    model = Flat(net, N_VOTERS, N_CANDS)
    accs, sues = [], []
    for u in T:
        w = int(predict(model, attack(model, u, kind, rng)[None])[0])
        accs.append(w == utility_winners(u[None])[0])
        sues.append(sue(u[None], [w]))
    rule = [sue(u[None], [rule_winner(attack_rule(u, kind, rng), kind)]) for u in T]
    return np.mean(accs), np.mean(sues), np.mean(rule)


if __name__ == "__main__":
    import time
    t0 = time.time()
    acc, s, r = run()
    print(f"approval: DeepSets accuracy {100*acc:.1f}%  SUE {s:.1f}   "
          f"rule SUE {r:.1f}  ({time.time()-t0:.0f}s)")
