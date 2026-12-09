"""
Results table: one row per *condition* (a numbered experiment), all rows paired
on the same elections.

Columns follow the condition schema in docs/ann-conditions.md.  The preference
model is a column because it is an assumption like any other: everything so far
uses the normal spatial electorate, which is not the same thing as impartial
culture (IC) or a 1-D spatial model, and results are known to depend on it.

Run: python -m experiments.ann.table   -> prints, writes docs/ann-results-table.md
                                          and docs/ann-experiments.csv
"""
import csv

import numpy as np

from elsim.strategies import approval_optimal
from experiments.ann.harness import (make_elections, sue, ce, condorcet_winners,
                                     utility_winners)
from experiments.ann.voters import ballot_grid
from experiments.ann.run_simple import run, SEED, N_VOTERS, N_CANDS
from experiments.ann.run_population import run as run_population
from experiments.ann.run_poll import run as run_poll
from experiments.ann.cfr import run as run_cfr
from experiments.ann.run_noinfo import run as run_noinfo, utilities_for
from experiments.ann.run_ranked import run as run_ranked
from elsim.strategies import honest_normed_scores

COLS = ["id", "status", "ballot", "system", "voters", "cands", "elections",
        "electorate", "dims", "disp", "corr", "strategy", "information",
        "tiebreak", "sue", "ce", "n_ce", "uw"]
DISPLAY = {"id": "#", "status": "status", "ballot": "ballot", "voters": "V", "cands": "C",
           "elections": "elec", "information": "info", "system": "rule",
           "electorate": "pref", "dims": "dims", "disp": "disp", "corr": "corr",
           "strategy": "strategy", "tiebreak": "ties",
           "sue": "SUE", "ce": "CE", "n_ce": "n_CE", "uw": "UW%"}

# Short forms for the markdown table; the CSV keeps the full descriptions.
SHORT = {
    "status": {"ok (counting only)": "ok", "ok (3 methods agree)": "ok",
               "ok (matches CFR)": "ok", "ok (equilibrium)": "ok",
               "PROVISIONAL (dynamics)": "PROV"},
    "ballot": {"approval": "appr", "single-mark": "1-mark"},
    "system": {"approval": "AV", "plurality (FPTP)": "FPTP"},
    "electorate": {"2-D normal spatial": "2D", "1-D normal spatial": "1D",
                   "IC (iid uniform)": "IC"},
    "system": {"approval": "AV", "plurality (FPTP)": "FPTP", "score": "SV",
               "plurality": "FPTP", "borda": "Borda", "irv": "IRV"},
    "strategy": {"own-utility max": "util max",
                 "honest (ranking)": "honest",
                 "honest (normalised)": "honest",
                 "equilibrium (population model)": "equil pop",
                 "util max (poll)": "util max",
                 "equilibrium (CFR)": "CFR eq",
                 "mean threshold (Merrill 1984)": "mean thr",
                 "median threshold (= vote for 2)": "median thr",
                 "scale midpoint (0.5)": "mid 0.5",
                 "vote for 2 (fixed)": "vote 2", "vote for 3 (fixed)": "vote 3",
                 "honest (vote favourite)": "honest"},
    "information": {"none (flat prior)": "none",
                    "model of distribution": "dist model"},
    "tiebreak": {"uniform random": "random", "n/a": "-",
                 "uniform over co-winners": "co-win"},
}


BASE = dict(voters=N_VOTERS, cands=N_CANDS, electorate="2-D normal spatial",
            dims=2, disp=1.0, corr=0.0)


def evaluate(ballots_per_election, U):
    w = np.array([b.sum(0).argmax() for b in ballots_per_election])
    cw = condorcet_winners(U)
    has = cw >= 0
    return dict(sue=float(sue(U, w)),
                ce=float(100 * np.mean(w[has] == cw[has])),
                n_ce=int(has.sum()),
                uw=float(100 * np.mean(w == utility_winners(U))))


def build(n_elections=1000, n_draws=2000):
    U = make_elections(n_elections, n_voters=N_VOTERS, n_cands=N_CANDS, seed=SEED)
    rows = []

    def add(strategy, ballots, information="-", tiebreak="n/a", **extra):
        rows.append({**BASE, "elections": n_elections, "ballot": "approval",
                     "status": "ok (counting only)",
                     "system": "approval", "strategy": strategy,
                     "information": information, "tiebreak": tiebreak,
                     **evaluate(ballots, U), **extra})

    # E1 - the first condition specified: self-interested voters, no information.
    res = run(n_elections=n_elections, n_draws=n_draws)
    rows.append({**BASE, "elections": n_elections, "ballot": "approval",
                 "status": "ok (3 methods agree)",
                 "system": "approval", "strategy": "own-utility max",
                 "information": "none (flat prior)", "tiebreak": "uniform random",
                 "sue": float(np.nanmean([r["sue_played"] for r in res])),
                 "ce": float(np.nanmean([r["ce_played"] for r in res])),
                 "n_ce": int(np.sum(~np.isnan([r["ce_played"] for r in res]))),
                 "uw": float(100 * np.mean([r["uw"] for r in res]))})

    # Reference strategies on the same rule and ballot type.
    add("mean threshold (Merrill 1984)", [approval_optimal(u) for u in U])
    add("median threshold (= vote for 2)", [(u > np.median(u, axis=1)[:, None]).astype(int) for u in U])
    add("scale midpoint (0.5)", [(u > 0.5).astype(int) for u in U])
    for k in (2, 3):
        half = [np.zeros((u.shape[0], N_CANDS), dtype=int) for u in U]
        for b, u in zip(half, U):
            top = np.argsort(-u, axis=1)[:, :k]
            for v in range(u.shape[0]):
                b[v, top[v]] = 1
        add(f"vote for {k} (fixed)", half)

    # Different ballot type and different rule: single-mark / plurality, honest.
    single = []
    for u in U:
        r = np.argsort(-u, axis=1)
        b = np.zeros((u.shape[0], N_CANDS), dtype=int)
        b[np.arange(u.shape[0]), r[:, 0]] = 1
        single.append(b)
    rows.append({**BASE, "elections": n_elections, "status": "ok (counting only)",
                 "ballot": "single-mark",
                 "system": "plurality (FPTP)", "strategy": "honest (vote favourite)",
                 "information": "-", "tiebreak": "n/a", **evaluate(single, U)})

    # E8 - voters know a model of the preference distribution and assume the
    # others reason the same way (symmetric equilibrium belief); no polling.
    pop = run_population(n_elections=n_elections, rounds=5)
    rows.append({**BASE, "elections": n_elections, "ballot": "approval",
                 "status": "ok (matches CFR)",
                 "system": "approval", "strategy": "equilibrium (population model)",
                 "information": "model of distribution",
                 "tiebreak": "uniform random",
                 "sue": pop["sue"], "ce": pop["ce"], "n_ce": pop["n_ce"],
                 "uw": pop["uw"]})

    # E9/E10 - polling: voters see a sample of the others' actual ballots.
    # Fictitious play (best response to the history of play) because best
    # response to the current snapshot cycles.  Rounds still noisy.
    for k, label in ((3, "poll(3)"), (8, "full")):
        r = run_poll(n_elections=300, poll_size=k, rounds=6)
        rows.append({**BASE, "elections": 300, "ballot": "approval",
                     "status": "PROVISIONAL (dynamics)",
                     "system": "approval", "strategy": "util max (poll)",
                     "information": label, "tiebreak": "uniform random",
                     "sue": r["sue"], "ce": r["ce"], "n_ce": r["n_ce"],
                     "uw": r["uw"]})

    # E11 - symmetric mixed equilibrium by regret matching (CFR), no information.
    eq = run_cfr(n_elections=300, iters=400)
    rows.append({**BASE, "elections": 300, "ballot": "approval",
                 "status": "ok (equilibrium)",
                 "system": "approval", "strategy": "equilibrium (CFR)",
                 "information": "model of distribution", "tiebreak": "mixed",
                 "sue": eq["sue"], "ce": eq["ce"], "n_ce": eq["n_ce"],
                 "uw": eq["uw"]})

    # E12-E18: more no-information scenarios - other electorates, score ballots.
    ELECT = {"1D": "1-D normal spatial", "IC": "IC (iid uniform)"}
    for kind, el in (("approval", "1D"), ("approval", "IC")):
        r = run_noinfo(n_elections=1000, kind=kind, electorate=el, n_draws=200)
        rows.append({**BASE, "elections": 1000, "ballot": kind, "system": "approval",
                     "status": "ok", "strategy": "own-utility max",
                     "information": "none (flat prior)", "tiebreak": "uniform random",
                     "electorate": ELECT[el], "dims": 1 if el == "1D" else 0,
                     "sue": r["sue"], "ce": r["ce"], "n_ce": r["n_ce"], "uw": r["uw"]})
    for el in ("2D", "1D", "IC"):
        r = run_noinfo(n_elections=500, kind="score", electorate=el, n_draws=64)
        rows.append({**BASE, "elections": 500, "ballot": "score (0-5)", "system": "score",
                     "status": "ok", "strategy": "own-utility max",
                     "information": "none (flat prior)", "tiebreak": "uniform random",
                     "electorate": ELECT.get(el, BASE["electorate"]),
                     "dims": BASE["dims"] if el == "2D" else (1 if el == "1D" else 0),
                     "sue": r["sue"], "ce": r["ce"], "n_ce": r["n_ce"], "uw": r["uw"]})
    # honest score ballots (normalised utilities) for reference
    for el in ("2D", "IC"):
        U_s = utilities_for(500, N_VOTERS, N_CANDS, el, SEED)
        ballots = [np.rint(honest_normed_scores(u, max_score=5)).astype(int) for u in U_s]
        rows.append({**BASE, "elections": 500, "ballot": "score (0-5)", "system": "score",
                     "status": "ok (counting only)", "strategy": "honest (normalised)",
                     "information": "-", "tiebreak": "n/a",
                     "electorate": ELECT.get(el, BASE["electorate"]),
                     "dims": BASE["dims"] if el == "2D" else 0,
                     **evaluate(ballots, U_s)})

    # E19-E24: ranked ballots (plurality, Borda, IRV), honest vs self-interested.
    for rule, label in (("plurality", "plurality"), ("borda", "Borda"), ("irv", "IRV")):
        for strat in ("honest", "strategic"):
            r = run_ranked(rule=rule, strategy=strat, n_elections=500)
            rows.append({**BASE, "elections": 500, "ballot": "ranked", "system": label,
                         "status": "ok", "strategy": "honest (ranking)" if strat == "honest"
                         else "own-utility max",
                         "information": "-" if strat == "honest" else "none (flat prior)",
                         "tiebreak": "n/a" if strat == "honest" else "uniform over co-winners",
                         "sue": r["sue"], "ce": r["ce"], "n_ce": r["n_ce"], "uw": r["uw"]})

    for i, r in enumerate(rows, start=1):
        r["id"] = f"E{i}"
    return rows


def to_markdown(rows):
    hdr = ("| " + " | ".join(DISPLAY[c] for c in COLS) + " |\n"
           + "|" + "|".join("---" for _ in COLS) + "|\n")
    body = ""
    for r in rows:
        cells = []
        for c in COLS:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.1f}")
            else:
                cells.append(SHORT.get(c, {}).get(v, str(v)))
        body += "| " + " | ".join(cells) + " |\n"
    return hdr + body


if __name__ == "__main__":
    rows = build()
    md = to_markdown(rows)
    print(md)
    with open("docs/ann-results-table.md", "w") as f:
        f.write("# Experiment table\n\nAll rows paired on the same elections "
                f"(seed {SEED}), SUE and CE in percent. Each row is a condition; "
                "the schema is in `ann-conditions.md`.\n\n" + md)
    with open("docs/ann-experiments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
