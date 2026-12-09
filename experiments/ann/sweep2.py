"""
V x C sweeps for the verified no-information condition, across ballot formats
and electorate models.  Writes docs/ann-sweep2.md and docs/ann-sweep2.csv.
"""
import csv
import itertools
import time

import numpy as np

from experiments.ann.run_noinfo import run

CONFIGS = [
    ("approval", 5, "2D", 100), ("approval", 5, "IC", 100),
    ("score", 5, "2D", 64),
]
VS, CS = (3, 5, 9, 15, 25), (3, 5, 7, 9)


def build(n_elections=200):
    rows = []
    for kind, ms, el, draws in CONFIGS:
        cs = CS if kind == "approval" else (3, 4, 5)
        for V, C in itertools.product(VS, cs):
            t0 = time.time()
            r = run(n_elections=n_elections, n_voters=V, n_cands=C, kind=kind,
                    max_score=ms, electorate=el, n_draws=draws)
            rows.append(dict(ballot=kind, electorate=el, V=V, C=C,
                             elections=n_elections, **{k: r[k] for k in
                                                       ("sue", "ce", "uw", "ballot_load")}))
            print(f"# {kind} {el} V={V} C={C} {time.time()-t0:.0f}s", flush=True)
    return rows


def markdown(rows):
    md = ("# V x C sweeps, no-information condition\n\n"
          "One-shot best response to a flat prior. 200 elections per cell, "
          "2-D or IC electorate as stated.\n")
    for kind, ms, el, _ in CONFIGS:
        sub = [r for r in rows if r["ballot"] == kind and r["electorate"] == el]
        if not sub:
            continue
        cs = sorted({r["C"] for r in sub})
        md += f"\n## {kind} / {el}: SUE %\n\n| V \\ C | " + " | ".join(map(str, cs)) + " |\n"
        md += "|---|" + "|".join("---" for _ in cs) + "|\n"
        for V in VS:
            cells = []
            for C in cs:
                v = [r["sue"] for r in sub if r["V"] == V and r["C"] == C]
                cells.append(f"{v[0]:.1f}" if v else "-")
            md += f"| {V} | " + " | ".join(cells) + " |\n"
        md += f"\n## {kind} / {el}: CE %\n\n| V \\ C | " + " | ".join(map(str, cs)) + " |\n"
        md += "|---|" + "|".join("---" for _ in cs) + "|\n"
        for V in VS:
            cells = []
            for C in cs:
                v = [r["ce"] for r in sub if r["V"] == V and r["C"] == C]
                cells.append(f"{v[0]:.1f}" if v else "-")
            md += f"| {V} | " + " | ".join(cells) + " |\n"
    return md


if __name__ == "__main__":
    rows = build()
    with open("docs/ann-sweep2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = markdown(rows)
    open("docs/ann-sweep2.md", "w").write(md)
    print(md)
