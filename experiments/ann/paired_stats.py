"""
Paired comparison for the simplest condition: honest approval voting vs the
same rule with self-interested voters (9 voters, no information).

Paired, because both arms see the *same* elections; comparing two marginal means
with their own standard deviations would drown the effect in between-election
variance (SUE sd is ~18 across elections, the effect is ~1).

Run: python -m experiments.ann.paired_stats
"""
import numpy as np
from scipy import stats

from experiments.ann.run_simple import run


def main(n_elections=1000, n_draws=2000):
    rows = run(n_elections=n_elections, n_draws=n_draws)
    d_sue = np.array([r["sue_played"] - r["sue_honest"] for r in rows])
    d_ce = np.array([r["ce_played"] - r["ce_honest"] for r in rows])
    ok = ~np.isnan(d_ce)
    print(f"{len(rows)} elections, {rows[0]['approvals']:.2f} approvals per ballot")
    for name, d in (("SUE", d_sue), ("CE", d_ce[ok])):
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"  {name}: mean diff {d.mean():+6.2f}  SE {se:.2f}  n={len(d)}  "
              f"t={d.mean()/se:.2f}  p={stats.ttest_1samp(d, 0).pvalue:.2g}")
    print(f"  CE: unchanged {np.sum(d_ce[ok] == 0)}, gained {np.sum(d_ce[ok] > 0)}, "
          f"lost {np.sum(d_ce[ok] < 0)}")
    changed = np.mean([r["sue_played"] != r["sue_honest"] for r in rows])
    print(f"  winner changed by strategy in {100*changed:.0f}% of elections")


if __name__ == "__main__":
    main()
