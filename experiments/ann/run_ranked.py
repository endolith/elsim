"""
Ranked-ballot conditions (E19-E24): plurality, Borda and IRV, honest vs
self-interested voters, no information.

A self-interested voter enumerates all C! rankings against a flat prior over the
other voters' rankings.  Outcome ties are sampled uniformly from the co-winner
mask (see ranked.py), which keeps the tie-break out of the voter's hands and out
of the metric's bias.
"""
import numpy as np

from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from experiments.ann.ranked import MASK_RULES, play_noinfo, rankings


def run(rule="borda", strategy="strategic", n_elections=500, n_voters=9,
        n_cands=5, n_draws=64, seed=20261209):
    rng = np.random.default_rng(seed)
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)
    rule_fn = MASK_RULES[rule]
    cw = condorcet_winners(U)
    uw = utility_winners(U)
    s, c, u_ok = [], [], []
    for i, u in enumerate(U):
        ballots = rankings(u) if strategy == "honest" else play_noinfo(
            u, rule, n_draws=n_draws, rng=rng)
        mask = rule_fn(ballots)
        # one outcome per election: sample uniformly among co-winners of every
        # ballot's ambiguity, then tally the resulting winner votes
        wins = np.array([np.flatnonzero(m)[rng.integers(m.sum())] for m in mask])
        w = int(np.bincount(wins, minlength=n_cands).argmax())
        s.append(sue(u[None], [w]))
        c.append(np.nan if cw[i] < 0 else 100.0 * (w == cw[i]))
        u_ok.append(100.0 * (w == uw[i]))
    c = np.array(c, float)
    return dict(sue=float(np.mean(s)), ce=float(np.nanmean(c)),
                n_ce=int((~np.isnan(c)).sum()), uw=float(np.mean(u_ok)))


if __name__ == "__main__":
    import time
    for rule in ("plurality", "borda", "irv"):
        for strat in ("honest", "strategic"):
            t0 = time.time()
            r = run(rule=rule, strategy=strat, n_elections=100)
            print(f"{rule:9s} {strat:9s} " + "  ".join(f"{k} {v:.1f}" for k, v in r.items())
                  + f"   {time.time()-t0:.0f}s")
