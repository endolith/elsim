"""
Both sides learned, one objective.

Ballots are relaxed to continuous approval vectors, so the voters' choices are
differentiable through the method.  Alternating updates:

  voter step  - maximise each voter's own expected utility of the winner,
                gradients flowing through the method (method frozen)
  method step - minimise cross-entropy against the utilitarian winner, with
                the ballots detached

Unlike the earlier supervised-on-self-attacks loop, the voters here are not
solving a discrete best response against a model that never saw them; both
sides move along gradients of the same game, so there is a stationary point to
converge to.  Evaluation uses hard ballots (logit > 0).
"""
import numpy as np
import torch
from torch import nn

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, N_VOTERS, N_CANDS
from experiments.ann.attack_baseline import attack_rule, rule_winner


class Method(nn.Module):
    def __init__(self, n_voters, n_cands, hidden=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_cands, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_cands))

    def forward(self, ballots):                 # (E, N, C) -> (E, C)
        h = self.phi(ballots)
        return self.rho(h.mean(1))


def run(n_train=300, n_test=40, iterations=250, seed=1):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    U = make_elections(n_train, N_VOTERS, N_CANDS, seed=100 + seed)
    T = make_elections(n_test, N_VOTERS, N_CANDS, seed=200 + seed)
    y = torch.tensor(utility_winners(U))
    Ut = torch.tensor(U, dtype=torch.float32)

    # voters: free logits per ballot entry, initialised at honest approval
    init = torch.tensor(np.stack([honest(u, 'approval') for u in U]),
                        dtype=torch.float32)
    logits = nn.Parameter(4 * (2 * init - 1))

    model = Method(N_VOTERS, N_CANDS)
    opt_m = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt_v = torch.optim.Adam([logits], lr=3e-2)

    for it in range(iterations):
        # voter step: own expected utility, gradient through the method
        opt_v.zero_grad()
        ballots = torch.sigmoid(logits)
        p = torch.softmax(model(ballots), dim=1)          # (E, C)
        own = (Ut * p[:, None, :]).sum(-1)                # (E, N)
        (-own.mean()).backward()
        opt_v.step()

        # method step: ballots detached, predict the utilitarian winner
        for _ in range(4):
            opt_m.zero_grad()
            out = model(torch.sigmoid(logits).detach())
            nn.functional.cross_entropy(out, y).backward()
            opt_m.step()

    # held-out elections: fresh voters, optimised against the frozen method
    Tm = torch.tensor(T, dtype=torch.float32)
    init_t = torch.tensor(np.stack([honest(u, 'approval') for u in T]),
                          dtype=torch.float32)
    logits_t = nn.Parameter(4 * (2 * init_t - 1))
    opt_t = torch.optim.Adam([logits_t], lr=3e-2)
    for _ in range(150):
        opt_t.zero_grad()
        p = torch.softmax(model(torch.sigmoid(logits_t)), dim=1)
        (-(Tm * p[:, None, :]).sum(-1).mean()).backward()
        opt_t.step()

    hard = (logits_t.detach() > 0).float()
    with torch.no_grad():
        pred = model(hard).argmax(1).numpy()
    learned = np.mean([sue(T[i][None], [int(pred[i])]) for i in range(len(T))])
    rule = np.mean([sue(T[i][None], [int(hard[i].sum(0).argmax())])
                    for i in range(len(T))])
    return learned, rule


if __name__ == "__main__":
    import time
    t0 = time.time()
    learned, rule = run()
    print(f"differentiable adversary (train): learned {learned:.1f}  "
          f"approval count {rule:.1f}  ({time.time()-t0:.0f}s)")
