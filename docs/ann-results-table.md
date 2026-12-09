# Experiment table

All rows paired on the same elections (seed 20261209), SUE and CE in percent. Each row is a condition; the schema is in `ann-conditions.md`.

| # | ballot | voting system | voters | cands | elections | preference model | dims | disp | corr | voter strategy | information | tie-break | SUE | CE | n (CE) | elects UW % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | approval | approval | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | own-utility max | none (flat prior) | uniform random | 91.9 | 68.4 | 952 | 73.3 |
| E2 | approval | approval | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | mean threshold (Merrill 1984) | - | n/a | 91.5 | 61.2 | 952 | 69.1 |
| E3 | approval | approval | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | median threshold (= vote for 2) | - | n/a | 87.3 | 70.2 | 952 | 67.9 |
| E4 | approval | approval | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | scale midpoint (0.5) | - | n/a | 90.7 | 59.5 | 952 | 69.2 |
| E5 | approval | approval | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | vote for 2 (fixed) | - | n/a | 87.3 | 70.2 | 952 | 67.9 |
| E6 | approval | approval | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | vote for 3 (fixed) | - | n/a | 82.6 | 53.2 | 952 | 57.1 |
| E7 | single-mark | plurality (FPTP) | 9 | 5 | 1000 | 2-D normal spatial | 2 | 1.0 | 0.0 | honest (vote favourite) | - | n/a | 72.9 | 68.3 | 952 | 57.6 |
