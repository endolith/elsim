"""
Does a learned approval method beat approval counting anywhere?

The 5-candidate 2-D case turned out to be approval counting's best case, so this
sweeps the conditions where the count is supposed to be weak: more candidates
(C = 5, 7, 9), one-dimensional and impartial-culture electorates, and a larger
electorate.  Both the method and the voters are re-optimised, and only attacked
SUE is reported.
"""
import numpy as np

from experiments.ann.harness import make_elections, sue, utility_winners
from experiments.ann.learned_method import honest, attack, N_CANDS
from experiments.ann.attack_baseline import attack_rule, rule_winner
from experiments.ann.deepsets_method import fit, Flat


def gen(n_elections, n_voters, n_cands, electorate, seed):
    if electorate == 'IC':                      # independent utilities = IC
        return np.random.default_rng(seed).random((n_elections, n_voters, n_cands))
    dims = 1 if electorate == '1D' else 2
    return make_elections(n_elections, n_voters, n_cands, dims=dims, seed=seed)


def run(n_cands, electorate, n_voters=11, n_train=150, n_test=30, seed=7):
    rng = np.random.default_rng(seed)
    U = gen(n_train, n_voters, n_cands, electorate, seed=10)
    T = gen(n_test, n_voters, n_cands, electorate, seed=20)
    y = utility_winners(U)
    net = fit(np.stack([honest(u, 'approval') for u in U]), y, epochs=80)
    flat = Flat(net, n_voters, n_cands)
    net = fit(np.stack([attack(flat, u, 'approval', rng) for u in U]), y, epochs=80)
    model = Flat(net, n_voters, n_cands)

    from experiments.ann.learned_method import predict
    learned = np.mean([sue(u[None], [int(predict(model, attack(model, u, 'approval', rng)[None], 'approval')[0])])
                       for u in T])
    rule = np.mean([sue(u[None], [rule_winner(attack_rule(u, 'approval', rng), 'approval')])
                    for u in T])
    return learned, rule


if __name__ == "__main__":
    print(f"{'C':>2} {'electorate':>10} {'N':>4} {'learned':>8} {'rule':>7} {'delta':>7}")
    for n_cands in (5, 7, 9):
        for electorate in ('2D', '1D', 'IC'):
            l, r = run(n_cands, electorate)
            print(f"{n_cands:>2} {electorate:>10} {11:>4} {l:>8.1f} {r:>7.1f} {l-r:>+7.1f}",
                  flush=True)
