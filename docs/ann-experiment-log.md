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
