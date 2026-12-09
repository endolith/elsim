# ANN voting-rule experiment — log

Running notes for the work described in `ann-score-ballot-voting.md`. Newest entries at the bottom.

## 2026-12-09 — voter side: exact best response, no hand-designed strategies

`experiments/ann/voters.py`. A voter is a utility vector plus an optimizer over the
ballot space; nothing else. For 5 candidates the ballot space is small (approval 32,
score 7,776, ranked 120), so the utility-maximising ballot is found by **enumeration**
— exact, no architecture, no strategy library. Beliefs about other voters come from a
poll sample, fitted to a Gaussian and scaled to the electorate; that is what makes a
voter feel pivotal, and it is the only knob that distinguishes "no information" from
"good polling".

Findings so far (20 elections, honest 2D spatial model, score ballots 0-5):

| voters | SUE, honest | SUE at equilibrium (rounds 2-5) | ballots changed |
|---|---|---|---|
| 5  | 99.4 | 84–96 (oscillating) | 100 % |
| 7  | 99.5 | 75–91 | 100 % |
| 9  | 100.0 | 83–96 | 99 % |
| 15 | 99.5 | 89–96 | 100 % |
| 25 | 99.9 | ~100 | — (see below) |

- **Distortion is real** for electorates of ≤ ~15 voters: every ballot moves, mean
  absolute deviation from honest ≈ 1.7 on a 0-5 scale, and SUE falls by roughly 5-20
  points. That is the regime where a better rule could pay off.
- **At 25 voters, best response collapses to indifference**: a single ballot can no
  longer flip the election, so every ballot is equally good and the enumeration picks
  the all-zero ballot. This is not abstention strategy, it is the pivotality problem —
  the reason to study small electorates or tight races rather than large ones.
- **Equilibria are mixed**: rounds oscillate rather than settling, i.e. no pure
  equilibrium exists here. The right score for a rule is therefore SUE averaged over
  the equilibrium *mixture*, not SUE on any single round.

### Correction (same day): the "all-zero ballot" was a bug, not a strategy

Three fixes, in order of damage:

1. **Inflated belief uncertainty.** I scaled the poll's variance by `sqrt(V-1)` even when the
   voter had observed *every* other ballot, so a 2-point margin was swamped by fake ±10 noise
   and all 7,776 ballots looked equally good. Now the belief is a finite-population correction:
   observe K of V−1, impute the rest, zero uncertainty when K = V−1.
2. **Simultaneous updates overshoot.** All voters best-responding at once is chaotic
   (SUE swinging between −16 and 62). Default is now sequential (Gauss-Seidel).
3. **Tie-break.** When a voter cannot change the outcome every ballot ties; the code used to
   pick index 0 (the all-zero ballot) and that cascaded into mass abstention. Ties now break
   toward the honest ballot.

Corrected picture at V = 25, full information, score ballots: honest SUE 100 → equilibrium
SUE bouncing in the 45-75 range, mean |ballot − honest| ≈ 1.9-2.3, and the ballots show the
classic distortions: burying a disliked rival and compromising onto a winnable candidate
(e.g. honest `[5,0,5,2,4]` → `[1,0,0,0,0]` to protect the favourite).

**Open artifact:** in some trajectories 15-70 % of voters still end on the all-zero ballot.
Each run is currently seeded from the clock, so runs are not reproducible; that has to be
fixed before those numbers can be trusted. Next: deterministic seeds, then instrument the
abstention cases directly.
