"""
Results table: one row per condition, all rows paired on the same elections.

Every row is a different assumption bundle (docs/ann-conditions.md).  Columns
follow the condition schema so the table is self-describing.

Run: python -m experiments.ann.table
"""
import numpy as np

from elsim.methods import fptp, approval
from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from elsim.strategies import approval_optimal
from experiments.ann.voters import ballot_grid
from experiments.ann.run_simple import run, SEED, N_VOTERS, N_CANDS

COLS = ["ballot", "system", "voters", "cands", "elections",
        "strategy", "information", "sue", "ce", "n_ce", "uw"]
DISPLAY = {"ballot": "ballot", "system": "voting system", "voters": "voters",
           "cands": "cands", "elections": "elections",
           "strategy": "voter strategy", "information": "information",
           "sue": "SUE", "ce": "CE", "n_ce": "n (CE)", "uw": "elects UW %"}


def evaluate(ballots_per_election, U):
    w = np.array([b.sum(0).argmax() for b in ballots_per_election])
    cw = condorcet_winners(U)
    has = cw >= 0
    return dict(sue=sue(U, w), ce=100 * np.mean(w[has] == cw[has]),
                n_ce=int(has.sum()),
                uw=100 * np.mean(w == utility_winners(U)))


def build(n_elections=1000, n_draws=2000):
    grid = ballot_grid(N_CANDS, kind="approval")
    U = make_elections(n_elections, n_voters=N_VOTERS, n_cands=N_CANDS, seed=SEED)
    rows = []

    # --- approval, mean-threshold heuristic (Merrill 1984, = elsim.approval_optimal)
    # Note: this is a *strategy*, not sincere expression. Approval ballots cannot
    # express a full ranking, so "honest" has no unique meaning; any threshold is
    # a convention. Kept as the conventional benchmark.
    honest = [approval_optimal(u) for u in U]
    rows.append(dict(ballot="approval", system="approval", voters=N_VOTERS,
                     cands=N_CANDS, elections=n_elections,
                     strategy="mean threshold (Merrill)", information="-",
                     **evaluate(honest, U)))
    # --- approval, median-threshold heuristic (the other common convention)
    median = [(u > np.median(u, axis=1)[:, None]).astype(int) for u in U]
    rows.append(dict(ballot="approval", system="approval", voters=N_VOTERS,
                     cands=N_CANDS, elections=n_elections,
                     strategy="median threshold", information="-",
                     **evaluate(median, U)))

    # --- approval, scale-midpoint heuristic (the other reading of "midpoint utility")
    mid = [(u > 0.5).astype(int) for u in U]
    rows.append(dict(ballot="approval", system="approval", voters=N_VOTERS,
                     cands=N_CANDS, elections=n_elections,
                     strategy="scale midpoint (0.5)", information="-",
                     **evaluate(mid, U)))

    # --- approval, self-interested voters (experiment 1)
    res = run(n_elections=n_elections, n_draws=n_draws)
    played = [r for r in res]
    rows.append(dict(ballot="approval", system="approval", voters=N_VOTERS,
                     cands=N_CANDS, elections=n_elections,
                     strategy="own-utility max", information="none (flat prior)",
                     sue=np.nanmean([r["sue_played"] for r in res]),
                     ce=np.nanmean([r["ce_played"] for r in res]),
                     n_ce=int(np.sum(~np.isnan([r["ce_played"] for r in res]))),
                     uw=np.mean([r["uw"] for r in res]) * 100))

    # --- approval, fixed "vote for half" rule (Weber k* = m/2)
    for k in (2, 3):
        half = [np.zeros_like(h) for h in honest]
        for b, u in zip(half, U):
            top = np.argsort(-u, axis=1)[:, :k]
            for v in range(u.shape[0]):
                b[v, top[v]] = 1
        rows.append(dict(ballot="approval", system="approval", voters=N_VOTERS,
                         cands=N_CANDS, elections=n_elections,
                         strategy=f"vote for {k}", information="-",
                         **evaluate(half, U)))

    # --- single-mark (plurality), honest
    rank = [np.argsort(-u, axis=1) for u in U]
    single = []
    for r in rank:
        b = np.zeros((r.shape[0], N_CANDS), dtype=int)
        b[np.arange(r.shape[0]), r[:, 0]] = 1
        single.append(b)
    rows.append(dict(ballot="single-mark", system="plurality (FPTP)", voters=N_VOTERS,
                     cands=N_CANDS, elections=n_elections, strategy="honest",
                     information="-", **evaluate(single, U)))
    return rows


def to_markdown(rows):
    hdr = "| " + " | ".join(DISPLAY[c] for c in COLS) + " |\n" + \
          "|" + "|".join("---" for _ in COLS) + "|\n"
    body = ""
    for r in rows:
        cells = []
        for c in COLS:
            v = r[c]
            cells.append(f"{v:.1f}" if isinstance(v, float) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return hdr + body


if __name__ == "__main__":
    rows = build()
    md = to_markdown(rows)
    print(md)
    open("docs/ann-results-table.md", "w").write(
        "# Experiment table\n\nAll rows paired on the same elections "
        f"(seed {SEED}). SUE and CE in percent.\n\n" + md)
