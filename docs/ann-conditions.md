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

## Simplest condition (2026-12-09)

`9 voters, 5 candidates, approval ballots, no information about the other voters or the
distribution of their behaviour.` Voters enumerate all 32 approval ballots and pick the one
maximising expected utility against a flat prior (each opponent's ballot uniform over the 32,
i.e. independent coin flips per candidate). One-shot: the belief does not move, so no dynamics.
No behavioural tie-break — ties are resolved uniformly at random and counted.

200 elections, seed 20261209:

| quantity | honest approval | strategic (no information) |
|---|---|---|
| SUE | 92.4 (sd 17.5) | 92.1 (sd 18.9) |
| CE (elections with a CW, n=194) | 67.5 | 74.7 |
| votes the utilitarian winner | — | 75.0 % |
| approvals per ballot | — | 2.16 (sd 0.29) |
| approves own favourite | — | 100 % |
| mean utility of approved / rejected | — | 0.89 / 0.24 |
| tie rate | — | 0.0 % |

Reading: with no information the optimal approval ballot is a sharp threshold - approve your
favourite plus roughly one more, reject the rest - and it is *not* more exploitative than
honest voting on SUE, though it does elect the Condorcet winner 7 points more often. Zero ties,
so the tie-break question is moot for this condition.

The one assumption that cannot be avoided: a voter with "no information" still needs a prior.
Flat over legal ballots is the maximum-entropy choice; `belief_bernoulli` is the same thing for
5 candidates (independent coin flips). A voter who instead assumed others vote honestly would
be a different, and arguably less neutral, condition.

## Correction: approval voting has no "honest" ballot

An approval ballot cannot express a full preference order, so there is no sincere/honest ballot to
report; every approval ballot is a threshold, and the threshold is a choice. The row previously
labelled "honest" was `utilities > mean(utilities)`, which is exactly
`elsim.strategies.approval_optimal`, i.e. **Merrill (1984)'s rule-of-thumb strategy**. It is a
strategy, not truth-telling. (For *score* ballots the normalised score is an affine transform of
utility, so "honest" is well defined there — that row will mean something else.)

Conventions in the table, 1000 paired elections, 9 voters, 5 candidates:

| approval threshold convention | approvals/ballot | SUE | CE |
|---|---|---|---|
| mean threshold (Merrill 1984 = `approval_optimal`) | ~2.5 | 91.5 | 61.2 |
| median threshold (= top 2 of 5, same as vote-for-2) | 2 | 87.3 | 70.2 |
| vote for k, k = 2 / 3 | 2 / 3 | 87.3 / 82.6 | 70.2 / 53.2 |
| own-utility max, flat prior (experiment 1) | 2.14 | 91.9 | 68.4 |

So the "+7 CE" earlier reported is not "truth vs strategy"; it is Merrill's heuristic vs exact
utility maximisation under ignorance. Both are strategies, and the comparison is still informative:
the optimizer matches the heuristic on utility (91.9 vs 91.5) and beats it on Condorcet
consistency (68.4 vs 61.2), which is the opposite trade-off from median/top-2 voting
(better CE, worse SUE).

## E8: voters know a model of the distribution (still no polling)

E1's ballot is *exactly* optimal for its belief — brute force over 32 approval ballots, no search.
The belief is therefore the only thing worth varying, and E8 varies it: voters know they are drawn
from a 2-D spatial electorate and assume the other voters reason the same way. The belief is the
population's own strategy distribution, found by fitting a reference population of 300 voters to a
fixed point (best-responding to itself; stable from round 3: 1.68 -> 1.70 approvals per ballot).
Nobody sees another voter's actual ballot.

| | E1 flat prior | E8 model of distribution |
|---|---|---|
| approvals per ballot | 2.14 | 1.70 |
| SUE | 91.9 | 86.5 |
| CE | 68.4 | 62.8 |
| elects utilitarian winner | 73.3 % | 65.7 % |

Knowing more makes them *worse off*. Believing the others are strategic, voters approve fewer
candidates (1.70 vs 2.14) and free-ride on other people's approvals, which degrades every outcome
measure. This is the first condition here where information is a liability, and it is the mirror
image of the Weber/Merrill result: their k* = m/2 was derived assuming *sincere* others.

## E9/E10: polling (and why these two rows are provisional)

Voters see a random sample of the other voters' actual ballots — 3 of 8 (E9), all 8 (E10) — and
impute the rest. Because the belief now depends on what people are writing, this is a dynamic:
sequential best-response rounds, fictitious play (each voter responds to a random past round, not
to the current snapshot; responding to the snapshot cycles badly).

| | E1 flat prior | E8 dist model | E9 poll(3) | E10 full info |
|---|---|---|---|---|
| SUE | 91.9 | 86.5 | 61.9 | 21.2 |
| CE | 68.4 | 62.8 | 54.9 | 32.6 |
| elects UW | 73.3 % | 65.7 % | 50.0 % | 30.0 % |

**Provisional.** Round-by-round SUE for E10 runs 5 → 29 with fictitious play and 44 → 60 with
snapshot best response: the answer depends on the update rule, so no single number is an
equilibrium yet. Treat the direction — information is disastrous for approval voting — as the
finding, and the magnitudes as unsettled. The correct object is a mixed-strategy equilibrium
(regret minimisation / CFR over the 32-ballot space per voter), not iterated pure best response.

## Why Weber's k* = C/2 differs from what the optimizer does

Weber's effectiveness formulas are independent of the number of voters (large-electorate limit) and
assume utilities i.i.d. across candidates (impartial culture), with every voter using the same fixed
k. Under exactly those assumptions the optimizer converges to his answer:

| C | optimiser's approvals, V = 9 | V = 25 | V = 101 | V = 501 | Weber k* |
|---|---|---|---|---|---|
| 3 | 1.67 | 1.40 | 1.45 | 1.45 | 1.5 |
| 5 | 2.00 | 2.16 | 2.35 | 2.64 | 2.5 |
| 9 | 3.44 | 3.92 | 4.30 | 4.57 | 4.5 |

With spatial (correlated) utilities the same sweep gives ~0.46·C rather than 0.50·C, because
correlated utilities make marginal approvals less valuable.

## E11: the equilibrium collapses, and why that is not a bug

CFR (regret matching, mean-field, 32 ballots per voter, 9 voters) converges: the regret gap
between the mixed strategy and its best response is 4e-4, so this *is* the equilibrium of the
no-information game as specified. It gives SUE 32.6 / CE 33.0, against 91.9 for E1's one-shot
best response to a flat prior.

The cause is in the equilibrium itself: the strategy has **support of 16 ballots** with a top
probability of only 0.30. With eight opponents, a single voter's ballot rarely changes the winner,
so most ballots are very nearly equally good (regret gap 4e-4 across the whole population). When
every action is almost equally good, mixing is optimal — and nine voters mixing over 16 ballots
each produce an outcome that is largely noise.

That means the small-electorate problem is **degenerate**: the equilibrium is unique as a
distribution but the *outcome* is dominated by the mixing, and any result depends on how
indifference is resolved. E1 resolved it by having the voter pick a definite best ballot (ties
broken at random only among exactly-equal actions); E11 resolves it with a full mixed equilibrium;
they disagree by 60 points of SUE and neither is wrong.

Two ways out, both legitimate, both worth running:

1. **Give voters beliefs with noise** — a poll of k of the V-1 ballots, with the rest imputed. Then
   expected utilities are strictly ranked (no exact ties), mixing stops being optimal, and the
   equilibrium is a function again rather than a lottery. That is E9's condition, which is
   well-posed and gives SUE ~62.
2. **Use larger electorates**, where the payoff differences per ballot shrink further but stay
   nonzero, so equilibrium play is sharp rather than indifferent.

Until one of those is chosen, E9/E10/E11 are the same story from three angles: information and
equilibrium reasoning cost approval voting a great deal, and the amount depends on which of several
defensible solution concepts you pick.

### Correction (same day): E11's collapse was an evaluation bug

The first version of E11 reported SUE 32.6. That was wrong. The equilibrium strategy was
learned *per voter*, then evaluated on fresh voters by averaging the mixes of the 5 nearest
population voters in utility space. Averaging probability vectors across *different people* is
meaningless: it fabricates ballots that nobody in particular wants.

Fixed by evaluating each fresh voter properly — their own equilibrium strategy is a best response
to the population mix, which is a per-voter computation. Corrected result:

| | E11 (corrected) | E11 (buggy) | E8 (iterated best response) |
|---|---|---|---|
| SUE | 81.9 | 32.6 | 86.5 |
| CE | 65.0 | 33.0 | 62.8 |
| approvals | 2.24 | — | 2.14 |
| best-response set size | 1.41 | — | — |

Two lessons, both important:

- **A broad population mix is not the same as individual randomness.** The population-average
  strategy touches 18 of 32 ballots only because different voters have different preferences;
  each *individual* has ~1.4 ballots that are exactly optimal. The "everyone is indifferent,
  therefore they all randomise" story was my misreading of an aggregate.
- **CFR and iterated best response agree** (81.9 vs 86.5), so the no-information equilibrium is
  real and the earlier "degenerate game" conclusion is withdrawn.

## E12-E18: more no-information scenarios (verified block)

All one-shot, flat prior, no dynamics; status "ok" in the table. Electorate models: 2-D spatial
(the default so far), 1-D spatial, and IC (impartial culture, i.i.d. uniform utilities). Ballot
formats: approval and score 0-5, with honest score ballots (normalised utilities) as a reference.

| # | ballot | pref | strategy | SUE | CE |
|---|---|---|---|---|---|
| E1 | approval | 2D | own-utility max | 91.9 | 68.4 |
| E2 | approval | 2D | mean threshold (Merrill) | 91.5 | 61.2 |
| E12 | approval | 1D | own-utility max | 84.5 | 52.5 |
| E13 | approval | IC | own-utility max | 80.4 | 71.4 |
| E17 | score | 2D | honest | 99.3 | 80.1 |
| E14 | score | 2D | own-utility max | 90.7 | 70.6 |
| E15 | score | 1D | own-utility max | 80.9 | 54.6 |
| E18 | score | IC | honest | 94.4 | 76.8 |
| E16 | score | IC | own-utility max | 78.2 | 68.4 |

Three things:

- **Honest score voting is nearly optimal** (99.3 SUE in 2-D): with a 0-5 ballot an honest voter
  reproduces the utilitarian ranking almost exactly. Strategy then costs 8.6 points (99.3 -> 90.7),
  which lands score voters essentially where strategic approval voters already are (91.9). Strategy
  equalises the two systems from opposite directions.
- **The electorate model matters more than the ballot.** 1-D spatial costs both systems ~10 points
  of SUE relative to 2-D; IC costs approval ~11 and score ~12. Any claim that ignores the
  preference model is not identified.
- Score voters use a mean total ballot weight of ~10 out of 25, i.e. they do not max out their
  favourite: the strategic score ballot compresses utilities rather than bullet voting.
