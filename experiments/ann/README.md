# Adversarial voter experiments (sandbox)

Research code for: *what do utility-maximising voters do under different voting rules, and what
does that do to social outcomes?* Nothing here is part of the `elsim` package, though `core.py`
is written to be liftable into it.

## Layout

| file | what it is |
|---|---|
| `core.py` | the primitives: ballot grid, expected utility, best ballot. Doctested, signed dtypes, no cross-voter mixing. |
| `harness.py` | metrics (SUE, CE, UW) and the electorate generator |
| `run_noinfo.py` | no-information condition: one-shot best response to a flat prior, any ballot format, any electorate |
| `run_population.py` | belief = the population's own strategy distribution, fitted by best response |
| `cfr.py` | symmetric mixed equilibrium by regret matching |
| `run_poll.py` | observed-ballot conditions (**provisional**: dynamics do not settle) |
| `run_simple.py` | the first condition (9 voters, approval, no information) |
| `sweep.py` | V x C grids |
| `table.py` | regenerates `docs/ann-results-table.md` and `docs/ann-experiments.csv` |
| `test_invariants.py` | 11 standalone invariant checks |

## Regenerating results

```
python -m experiments.ann.table            # writes docs/ann-results-table.md + .csv
python -m pytest tests/test_ann_golden.py tests/test_best_response.py
python -m experiments.ann.test_invariants
```

## Rules this code follows (each one exists because a bug broke it)

1. **Ballots are signed integers.** `uint8` subtraction wrapped (`0 - 5 == 251`), which made
   "vote as little as possible" look like the honest choice in a tie-break.
2. **No epsilon noise inside a belief.** `+1e-9` on a supposedly exact belief created strict
   preferences where there were ties, and the tie set collapsed to whatever the noise favoured.
3. **Never average strategies across different voters.** Probability vectors are per-person; the
   average of two voters' mixes is a ballot neither of them wants. This produced a 50-point error.
4. **`status` column in every table row.** `ok` means counting-only, agreement across solvers, or a
   solved equilibrium. `PROV` means the number depends on an update rule and should not be quoted.
5. **Golden numbers are pinned.** `tests/test_ann_golden.py` recomputes the deterministic rows and
   compares them to the published CSV, so the table cannot drift from the code.

## Known open problems

- The observed-ballot conditions (E9, E10) use dynamics that do not settle. They need a proper
  equilibrium solver for partial information, or they stay marked PROV.
- SUE's normalisation is under discussion upstream (elsim issues/PRs 88, 118, 119, 129); the
  absolute percentages may shift slightly when that settles. Comparisons between methods are
  unaffected.
