# Conditions (the assumption bundle for one run)

Vocabulary: a **condition** is the bundle of assumptions that defines one experiment. Every run
must name its condition and every condition must be reproducible from its row.

| field | meaning | values used so far |
|---|---|---|
| `ballot` | ballot format voters submit | `score` (0-5), `approval` |
| `information` | what a voter knows about other ballots | `none` (mean field, no polling), `poll(k)`, `full` |
| `n_voters` | electorate size | 5, 7, 9, 15, 25 |
| `n_cands` | candidates | 5 |
| `electorate` | preference model | `normal` (2-D spatial, `disp=1`, `corr=0`) |
| `utilities` | util scale | `normed_dist_utilities`, per-voter in [0, 1] |
| `voter_model` | how a voter chooses | exact best response by enumeration over the ballot grid |
| `tie_break` | choice among equally good ballots | honest-if-indifferent, else uniform |
| `updating` | how the population updates | `sequential` (Gauss-Seidel), `simultaneous` |
| `rounds` | best-response sweeps | 6 (SCORING uses rounds 3+) |
| `seed` | rng seed for the whole run | 0 |
| `metric` | reported numbers | SUE (primary), CE (secondary), plus \|ballot − honest\| and all-0/all-1 rates |

## Runs so far

10 elections each, seed 2, 6 rounds, SUE averaged over rounds 3-6:

| ballot | information | V | SUE honest | SUE equilibrium | mean \|eq − honest\| |
|---|---|---|---|---|---|
| approval | none | 9 | 95.7 | 96.8 | 0.04 |
| approval | none | 25 | 89.7 | 92.8 | 0.03 |
| approval | full | 9 | 95.7 | 96.5 | 0.03 |
| approval | full | 25 | 89.7 | 91.3 | 0.00 |
| score | none | 9 | 100.0 | 98.6 | 0.20 |
| score | none | 25 | 100.0 | 97.4 | 0.12 |
| score | full | 9 | 100.0 | 93.8 | 0.12 |
| score | full | 25 | 100.0 | 100.0 | 0.01 |

Reading: with the model now behaving sensibly, strategic voting shifts SUE only slightly —
score voting under full information with 25 voters is essentially indistinguishable from honest
voting, and approval voting is slightly *improved* by strategy. That inverts the earlier
bug-driven conclusion, so it should be re-checked before being believed (see open questions).

## Open questions about the model itself

- **`honest-if-indifferent` tie-break** may over-stabilise: it makes "do nothing new" optimal
  whenever the voter cannot change the outcome, which is most voters. Compare against uniform
  random tie-breaking and against "closest to honest in ranking, not in score".
- **Belief under `none`** is bootstrapped from the current profile, i.e. voters know the
  population's *behaviour distribution* but not individual ballots. A stricter no-information
  model would give them a prior that does not depend on the realised profile.
- **No mixed equilibria are represented** — only pure profiles reached by best-response
  dynamics. If cycles appear, the correct object is a distribution over profiles.
