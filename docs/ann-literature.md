# Does our sandbox reproduce the published strategic-voting results?

Short answer: yes for the threshold/counting results (Weber, Merrill, Smith 2022), no for the
Condorcet claim (Smith & Laslier 2006), and the reason is informative rather than embarrassing.

## Sources checked

- W. D. Smith, *How many candidates should a voter approve?* — rangevoting.org/HowManyApprove.html
- Weber (1977/1978), effectiveness of approval voting — implemented in this repo's `examples/`
- Merrill (1984) — `elsim.strategies.approval_optimal`, the mean-threshold rule
- Smith (2006) & Laslier (2006), *Approval yields Condorcet winners in practice* — rangevoting.org/AppCW.html
- Smith, *Strategy in Range Voting and COAF* — rangevoting.org/RVstrat.pdf

## Reproduced

| claim | source | ours |
|---|---|---|
| Optimal approval threshold is the expected utility of the winner | Smith 2022 §1 | the threshold rule costs 0.1–0.7 × 10⁻³ utility versus the exact optimum (`examples/strategic_approval_threshold.py`) |
| Approvals per ballot sit **a little below C/2** | Smith 2022 §2 | C = 3,5,7,9 → **1.48, 2.40, 3.50, 4.27** vs C/2 = 1.5, 2.5, 3.5, 4.5 |
| k\* = C/2 for approval effectiveness | Weber 1977 | exact under Weber's own assumptions (i.i.d. utilities, large V): 4.57 approvals at C = 9, V = 501 |
| Strategic range voting is ≈ approval-style | Smith, RVstrat.pdf | 91 % of the entries of the optimal score ballot are 0 or max at V = 9 — but the residual 9 % is worth +0.084 expected utility, so "approximately", not "exactly" |
| Self-interested voters approve roughly what Merrill's rule approves | Merrill 1984 | E1 vs E2: 2.14 vs 2.5 approvals, SUE 91.9 vs 91.5 |

## Not reproduced

**Claim:** "Strategic approval voting yields a Condorcet winner whenever one exists" (Smith 2006,
Laslier 2006).

| V | front-runner threshold rule, CE | iterated front-runner rule, CE |
|---|---|---|
| 9 | 81.6 % | 68.0 % |
| 25 | 78.4 % | 75.6 % |
| 101 | 88.2 % | 80.7 % |

Never close to 100 %. The proof is not in dispute — it is a clean argument — but it assumes that
every voter places their threshold **between the approval winner A and the Condorcet winner C**,
which requires knowing that the race is A vs C. Our voters derive front-runners from honest
approval support, which is not that pair, and sometimes not the pair under the strategic ballots
either. So the gap is about **information**, exactly as Smith says ("under reasonable assumptions
about the strategic behavior of approval voters").

That also explains the pattern in the main table: strategic approval reaches CE ≈ 70 % at V = 9 and
does not climb to 100 % as the electorate grows, because making V larger does not tell a voter
which two candidates are actually in contention.

## What would settle it

Give voters a belief about winner probabilities (a poll of the top two, or a full distribution of
expected scores) and recompute. That is E9/E10 territory, which is still marked PROV because the
dynamics do not converge — so the honest state of play is that our results reproduce the
threshold/model-free results and leave the Condorcet claim resting on an assumption we have not
given our voters.
