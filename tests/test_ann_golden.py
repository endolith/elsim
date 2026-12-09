"""Golden regression tests: the deterministic rows must reproduce exactly.

These are the numbers conclusions get drawn from, so they are pinned.  They are
counting-only (fixed ballots, no optimisation, no randomness), so any change
here means either a deliberate model change or a bug.

If a model change is intended, update the constants *and* docs/ann-experiments.csv
in the same commit.
"""
import csv
import os

import numpy as np
import pytest

from elsim.strategies import approval_optimal
from experiments.ann.harness import make_elections, sue, condorcet_winners

# recomputed from (9 voters, 5 candidates, 2-D spatial, seed 20261209)
GOLDEN = {
    "E2": dict(sue=91.4822361275, ce=61.2394957983),   # mean threshold (Merrill)
    "E3": dict(sue=87.3202980002, ce=70.1680672269),   # median threshold = vote for 2
}


def _electorate():
    return make_elections(1000, n_voters=9, n_cands=5, seed=20261209)


def _metrics(ballots, U):
    cw = condorcet_winners(U)
    has = cw >= 0
    w = np.array([b.sum(0).argmax() for b in ballots])
    return sue(U, w), 100 * np.mean(w[has] == cw[has])


@pytest.mark.parametrize("key,strategy", [("E2", "approval_optimal"), ("E3", "median")])
def test_deterministic_rows_reproduce(key, strategy):
    U = _electorate()
    if strategy == "approval_optimal":
        ballots = [approval_optimal(u) for u in U]
    else:
        ballots = [(u > np.median(u, axis=1)[:, None]).astype(int) for u in U]
    s, c = _metrics(ballots, U)
    assert s == pytest.approx(GOLDEN[key]["sue"], abs=1e-9)
    assert c == pytest.approx(GOLDEN[key]["ce"], abs=1e-9)


def test_published_table_matches_the_code():
    """docs/ann-experiments.csv is generated; it must not drift from these numbers."""
    path = os.path.join(os.path.dirname(__file__), os.pardir,
                        "docs", "ann-experiments.csv")
    if not os.path.exists(path):
        pytest.skip("results csv not generated in this checkout")
    with open(path, newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    for key, vals in GOLDEN.items():
        assert float(rows[key]["sue"]) == pytest.approx(vals["sue"], abs=1e-6)
        assert float(rows[key]["ce"]) == pytest.approx(vals["ce"], abs=1e-6)
    assert all(r["status"] in {"ok (counting only)", "ok (3 methods agree)",
                              "ok (matches CFR)", "ok (equilibrium)", "ok",
                              "PROVISIONAL (dynamics)", ""}
               for r in rows.values())
