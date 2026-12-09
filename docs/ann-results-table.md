# Experiment table

All rows paired on the same elections (seed 20261209), SUE and CE in percent. Each row is a condition; the schema is in `ann-conditions.md`.

| # | status | ballot | rule | V | C | elec | pref | dims | disp | corr | strategy | info | ties | SUE | CE | n_CE | UW% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | util max | none | random | 91.9 | 68.4 | 952 | 73.3 |
| E2 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | mean thr | - | - | 91.5 | 61.2 | 952 | 69.1 |
| E3 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | median thr | - | - | 87.3 | 70.2 | 952 | 67.9 |
| E4 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | mid 0.5 | - | - | 90.7 | 59.5 | 952 | 69.2 |
| E5 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | vote 2 | - | - | 87.3 | 70.2 | 952 | 67.9 |
| E6 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | vote 3 | - | - | 82.6 | 53.2 | 952 | 57.1 |
| E7 | ok | 1-mark | FPTP | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | honest | - | - | 72.9 | 68.3 | 952 | 57.6 |
| E8 | ok | appr | AV | 9 | 5 | 1000 | 2D | 2 | 1.0 | 0.0 | equil pop | dist model | random | 86.5 | 62.8 | 952 | 65.7 |
| E9 | PROV | appr | AV | 9 | 5 | 300 | 2D | 2 | 1.0 | 0.0 | util max | poll(3) | random | 61.9 | 54.9 | 288 | 50.0 |
| E10 | PROV | appr | AV | 9 | 5 | 300 | 2D | 2 | 1.0 | 0.0 | util max | full | random | 21.2 | 32.6 | 288 | 30.0 |
| E11 | ok | appr | AV | 9 | 5 | 300 | 2D | 2 | 1.0 | 0.0 | CFR eq | dist model | mixed | 81.9 | 65.0 | 283 | 62.0 |
| E12 | ok | appr | AV | 9 | 5 | 1000 | 1D | 1 | 1.0 | 0.0 | util max | none | random | 84.5 | 52.5 | 1000 | 54.1 |
| E13 | ok | appr | AV | 9 | 5 | 1000 | IC | 0 | 1.0 | 0.0 | util max | none | random | 80.4 | 71.4 | 783 | 66.9 |
| E14 | ok | score (0-5) | SV | 9 | 5 | 500 | 2D | 2 | 1.0 | 0.0 | util max | none | random | 90.7 | 70.6 | 473 | 71.6 |
| E15 | ok | score (0-5) | SV | 9 | 5 | 500 | 1D | 1 | 1.0 | 0.0 | util max | none | random | 80.9 | 54.6 | 500 | 53.8 |
| E16 | ok | score (0-5) | SV | 9 | 5 | 500 | IC | 0 | 1.0 | 0.0 | util max | none | random | 78.2 | 68.4 | 392 | 65.4 |
| E17 | ok | score (0-5) | SV | 9 | 5 | 500 | 2D | 2 | 1.0 | 0.0 | honest | - | - | 99.3 | 80.1 | 473 | 93.6 |
| E18 | ok | score (0-5) | SV | 9 | 5 | 500 | IC | 0 | 1.0 | 0.0 | honest | - | - | 94.4 | 76.8 | 392 | 83.4 |
