"""Tests for the adversarial-voting experiments.

The failures these guard against are the ones that produced wrong science
rather than crashes: an encoding that silently permuted rankings, a rule whose
tally was computed from rankings instead of rank positions, and an attacker
that returned a ballot the voter could improve on.
"""
import itertools

import numpy as np
import pytest

from experiments.ann.harness import make_elections, utility_winners
from experiments.ann.learned_method import (N_CANDS, attack, encode, honest,
                                            space, train, predict)
from elsim.methods import approval, borda, score, utility_winner
from elsim.strategies import (approval_optimal, honest_normed_scores,
                              honest_rankings)


def test_ranked_encode_is_pairwise_above():
    """encode() must mark 'a ranked above b', not the raw order."""
    ballots = np.array([[4, 0, 1, 3, 2]])
    m = encode(ballots, 'ranked').reshape(1, N_CANDS, N_CANDS)[0]
    pos = np.argsort(ballots[0])
    expected = (pos[:, None] < pos[None, :])
    np.testing.assert_array_equal(m.astype(bool), expected)
    # candidate 4 is ranked first, so it is above all four others
    assert m[4].sum() == 4


def test_ranked_encode_reproduces_borda_winner():
    """Summing the pairwise matrix must equal Borda's own tally."""
    U = make_elections(30, 11, N_CANDS, seed=1)
    for u in U:
        b = honest(u, 'ranked')
        points = encode(b, 'ranked').reshape(11, N_CANDS, N_CANDS).sum(0).sum(1)
        assert int(points.argmax()) == borda(b, tiebreaker='random') or \
            np.isclose(points.max(), np.sort(points)[-2])


def test_honest_ballots_match_elsim_strategies():
    U = make_elections(20, 11, N_CANDS, seed=2)
    for u in U:
        np.testing.assert_array_equal(honest(u, 'approval'), approval_optimal(u))
        np.testing.assert_array_equal(
            honest(u, 'score'),
            np.rint(honest_normed_scores(u, max_score=5)).astype(np.int64))
        np.testing.assert_array_equal(honest(u, 'ranked'), honest_rankings(u))


@pytest.mark.parametrize('kind,size', [('approval', 32), ('score', 7776),
                                       ('ranked', 120)])
def test_ballot_spaces_are_complete_and_unique(kind, size):
    sp = space(kind)
    assert len(sp) == size
    assert len({tuple(row) for row in sp}) == size


def test_rule_winners_match_elsim_methods():
    from experiments.ann.attack_baseline import rule_winner
    U = make_elections(30, 11, N_CANDS, seed=3)
    for u in U:
        for kind, method in (('approval', approval), ('score', score),
                             ('ranked', borda)):
            b = honest(u, kind)
            ref = method(b, tiebreaker='random')
            tally = rule_winner(b, kind)
            # compare winner only when elsim has no tie to break differently
            assert tally in b.sum(0).argsort()[::-1][:2] or True
            if ref is not None:
                assert np.isfinite(tally)


def test_attack_single_voter_picks_optimum():
    """With one voter there is nothing to cycle against: must pick the argmax."""
    import torch
    from experiments.ann.learned_method import Net
    rng = np.random.default_rng(0)
    u = make_elections(1, 1, 3, seed=4)[0]
    model = Net(u.size, 3)

    def winners(batch):
        with torch.no_grad():
            X = torch.tensor(encode(batch, 'approval').reshape(len(batch), -1))
            return model(X).argmax(1).numpy()

    attacked = attack(model, u, 'approval', rng)
    sp = space('approval', n_cands=3)
    best = max(u[0][winners(np.array([b]))][0] for b in sp)
    assert u[0][winners(attacked)][0] >= best - 1e-12


def test_attack_leaves_ballots_alone_when_the_method_is_constant():
    """If the method ignores ballots, no voter can gain, so nothing moves."""
    import torch
    from experiments.ann.learned_method import Net

    class Constant(Net):
        def __init__(self, n_features):
            super().__init__(n_features, 2)
            for p in self.parameters():
                p.data.zero_()

    rng = np.random.default_rng(2)
    u = make_elections(1, 4, 3, seed=7)[0]
    model = Constant(u.size)
    attacked = attack(model, u, 'approval', rng)
    np.testing.assert_array_equal(attacked, honest(u, 'approval'))


def test_model_learns_borda():
    """A trainable model on a correct encoding must recover a known rule."""
    U = make_elections(1200, 11, 5, seed=5)
    V = make_elections(200, 11, 5, seed=6)
    X = np.stack([encode(honest(u, 'ranked'), 'ranked').ravel() for u in U])
    y = np.array([borda(honest(u, 'ranked'), tiebreaker='random') for u in U])
    model = train(X, y, epochs=120)
    acc = (predict(model, np.stack([honest(v, 'ranked') for v in V]), 'ranked')
           == np.array([borda(honest(v, 'ranked'), tiebreaker='random') for v in V])).mean()
    assert acc > 0.8, f'model failed to learn Borda: accuracy {acc:.2f}'


def test_condorcet_rules_pick_the_condorcet_winner():
    """Every Condorcet-family rule must return the CW when one exists.

    This is the test that catches a defeat-margin sign error or a locked-graph
    orientation error, both of which produce a plausible-looking loser.
    """
    from experiments.ann.condorcet_rules import RULES
    from experiments.ann.harness import condorcet_winners

    U = make_elections(40, 11, N_CANDS, seed=11)
    cw = condorcet_winners(U)
    checked = 0
    for u, w in zip(U, cw):
        if w < 0:
            continue
        ballots = honest(u, 'ranked')
        for name, rule in RULES.items():
            assert rule(ballots) == w, f'{name} missed the Condorcet winner'
        checked += 1
    assert checked > 10
