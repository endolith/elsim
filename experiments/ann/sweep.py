"""
Sweep over electorate size V and candidate count M for the no-information
condition (E1's strategy), with the reference strategies of E2/E3 alongside.

Everything is one-shot: each voter best-responds once to a flat prior, so the
cost is V * B * D * M per election with B = 2^M approval ballots.

Run: python -m experiments.ann.sweep
"""
import itertools
import time

import numpy as np

from elsim.strategies import approval_optimal
from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from experiments.ann.voters import ballot_grid
from experiments.ann.run_population import expected_utility_matrix, pick

SEED = 20261209


def ballots_for(strategy, U, grid, profiles, rng):
    n_voters, n_cands = U.shape
    if strategy == "util max":
        idx, _ = pick(expected_utility_matrix(U, profiles, grid, chunk=32), rng)
        return grid[idx]
    if strategy == "mean thr":
        return approval_optimal(U).astype(int)
    if strategy == "median thr":
        return (U > np.median(U, axis=1)[:, None]).astype(int)
    if strategy.startswith("vote "):
        k = int(strategy.split()[1])
        b = np.zeros((n_voters, n_cands), dtype=int)
        top = np.argsort(-U, axis=1)[:, :k]
        for v in range(n_voters):
            b[v, top[v]] = 1
        return b
    raise ValueError(strategy)


def run_point(n_voters, n_cands, n_elections=200, n_draws=300, seed=SEED,
              strategies=("util max", "mean thr", "median thr")):
    grid = ballot_grid(n_cands, kind="approval")
    rng = np.random.default_rng(seed)
    U = make_elections(n_elections, n_voters=n_voters, n_cands=n_cands, seed=seed)
    out = {s: dict(sue=[], ce=[], uw=[], approvals=[]) for s in strategies}
    for u in U:
        profiles = grid[rng.integers(0, len(grid), size=(n_draws, n_voters - 1))]
        cw = condorcet_winners(u[None])[0]
        uw = utility_winners(u[None])[0]
        for s in strategies:
            b = ballots_for(s, u, grid, profiles, rng)
            w = b.sum(0).argmax()
            out[s]["sue"].append(sue(u[None], [w]))
            out[s]["ce"].append(np.nan if cw < 0 else 100.0 * (w == cw))
            out[s]["uw"].append(100.0 * (w == uw))
            out[s]["approvals"].append(b.sum(1).mean())
    res = {}
    for s in strategies:
        d = {k: np.array(v, float) for k, v in out[s].items()}
        res[s] = dict(sue=float(np.nanmean(d["sue"])),
                      ce=float(np.nanmean(d["ce"])),
                      uw=float(d["uw"].mean()),
                      approvals=float(d["approvals"].mean()),
                      n_ce=int((~np.isnan(d["ce"])).sum()))
    return res


import csv

def main(vs=(3, 5, 9, 15, 25), ms=(3, 5, 7, 9), n_elections=1000, n_draws=500):
    t0 = time.time()
    rows = []
    for V, M in itertools.product(vs, ms):
        r = run_point(V, M, n_elections=n_elections, n_draws=n_draws)
        for s, d in r.items():
            rows.append(dict(V=V, C=M, strategy=s, elections=n_elections,
                             **{k: d[k] for k in ("approvals", "sue", "ce", "uw", "n_ce")}))
        print(f"# {V}x{M} done {time.time()-t0:.0f}s", flush=True)

    with open("docs/ann-sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    md = "# V x M sweep (approval, no information)\n\n"
    md += (f"One-shot best response to a flat prior (E1's strategy) against "
           f"reference strategies, {n_elections} elections per cell, "
           f"2-D spatial electorate.\n\n")
    for metric, label in (("sue", "SUE %"), ("ce", "CE %"), ("approvals", "approvals per ballot")):
        md += f"## {label}\n\n| V \\ M | " + " | ".join(str(m) for m in ms) + " |\n"
        md += "|---|" + "|".join("---" for _ in ms) + "|\n"
        for V in vs:
            cells = []
            for M in ms:
                v = [r[metric] for r in rows if r["V"] == V and r["C"] == M
                     and r["strategy"] == "util max"][0]
                cells.append(f"{v:.1f}")
            md += f"| {V} | " + " | ".join(cells) + " |\n"
        md += "\n"
    md += "## Reference strategies (SUE %)\n\n| V | M | " + " | ".join(s for s in ("util max", "mean thr", "median thr")) + " |\n|---|---|---|---|---|\n"
    for V in vs:
        for M in ms:
            cells = [f"{[r["sue"] for r in rows if r["V"]==V and r["C"]==M and r["strategy"]==s][0]:.1f}"
                     for s in ("util max", "mean thr", "median thr")]
            md += f"| {V} | {M} | " + " | ".join(cells) + " |\n"
    open("docs/ann-sweep.md", "w").write(md)
    print(md)

if __name__ == "__main__":
    main()
