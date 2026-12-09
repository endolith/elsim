# ANN score ballot voting

> Note: code for this project will be written by an LLM coding agent (opencode), not by hand. This README is the spec / design document.

Adversarial experiment: **neural networks as voters** AND as the **voting method**. Voters distort their ballots to make their own candidate win; the method network tries to find the true utilitarian winner anyway from the distorted ballots.

Originates from the elsim repo's `machine_learning` branch — `examples/neural_network_score_ballots.py` (Nov 2022 – Jan 2023). See the "Crazy neural network thing" plan in `Election simulator 3000/../` development notes for the broader idea.

## Idea

**Adversarial setup** — two kinds of network, trying to defeat each other:

- **Voter networks** each want to game the system to make **their own** preferred candidate win. They distort their ballots to influence the outcome, given the (noisy / incomplete) information they have.
  - Voters strategizing independently vs colluding with each other
  - Voters with zero information about each other vs polls to strategize from
- **The voting-method network** wants to find the **true utilitarian winner** *anyway*, despite the ballots being gamed/distorted — i.e. see through the strategy by reconstructing hidden preferences from the distorted ballots.

Then (ideally) adapt the winning approach into something usable in the real world.

This is an adversarial **information-recovery** problem: the voters add noise (motivated distortion), and the method must extract the genuine signal.

## Ballot types (a primary axis of the experiment)

Trying a bunch of **different ballot types** is part of the experiment — the ballot format is NOT fixed. A central question: **do some ballot types resist gaming better than others?** Each ballot type constrains what a voter *can* distort.

Candidate ballot types to test:

- **Score / range ballots** (e.g. 0–5, 0–10)
- **Approval ballots** (approve / not)
- **Ranked / ordinal ballots** (full or partial ranking)
- **Cumulative / allocation ballots** (fixed budget of points)
- **Pairwise ballots** (a ranking per pairwise matchup)
- **Score with approval threshold** (score ballot that also carries an explicit approve/not line)
- **Coarsened / quantized** variants of the above.
- **Newly invented types…**

Hypothesis to test: whether the *expressiveness* of a ballot type trades off against its *manipulability* — the coarser the ballot, the less room there is to distort, but the less information the method has to work with. The setup is run across ballot types, and they are compared by how well the recovered winner tracks the true utilitarian winner and resists gaming.

## Case / ground truth

- **First case:** spatial model of voting (the "political compass" latent policy space, euclidean distances), with the **utilitarian winner** (sum of utilities) as the "best candidate" target.
- Other targets are also of interest: **Condorcet winner**, and possibly other metrics.
- Spatial model caveat: results are highly sensitive to the utility-decay assumptions, and may not reflect real voter decision-making. Keep in mind for external validity.

## Framework

- **PyTorch.** The end goal needs custom training loops (adversarial co-evolution, not `model.fit`), custom / composed loss and reward functions, and vectorized optimization across elections. PyTorch is imperative, handles arbitrary training loops, interops cleanly with the numpy-based `elsim`, and handles the variable input/output sizes that will be needed.
- **TensorFlow is out** — in maintenance mode, and its `compile`/`fit` + callback design fights custom adversarial loops. 
- **Keras 3** is backend-agnostic but buys little here since a coding agent writes the code.  (Though readability by other people does matter somewhat.)
- **Plain numpy** will still be used for the non-differentiable parts: the evolutionary / CFR voter-strategy side and all the election / utility math. Use PyTorch where autodiff is needed; numpy everywhere else.

## The starter (`elsim/examples/neural_network_score_ballots.py`)

Hand-written sketch, **not** the end goal. For reference only:

- Input: score ballots, shape `(n_voters, n_cands)` (flattened).
- Hidden layer: 128 `tanh` units; output `n_cands` with `softmax` (classification over which candidate is the utilitarian winner).
- Loss `categorical_crossentropy`; optimizer `adam`.
- Training data: spatial-model elections, scored with `approval_optimal`; labels from `utility_winner`.

It is hard-coded to **score ballots only**; the real project must handle all the ballot types above.

## Key cautions & pointers from the discussion

- **Interpretability tension:** a GAN/NN gives an inscrutable black box. The pragmatic use is as an **upper bound / inspiration** (a black box that works amazingly well), while separately pursuing interpretable strategies (decision trees / CFR like poker AI, or evolutionary-adapted heuristics).
- **More defensible alternative metric:** measure **Positive Involvement / manipulability violation rates** without assuming strategies (arxiv 2106.11502) — a cleaner "how manipulable is this method" measure.
- **Spatial models are a litmus test only** — not close to how voters actually decide.

## Relevant papers

- `arxiv 2012.02811` — Modeling Voters in Multi-Winner Approval Voting.
- NeurIPS 2019 AI for Social Good — "learning a voting rule" via ML to satisfy customizable fairness criteria (closest to the "learn the method" goal).
- AI4SG 2023 (amulyayadav.github.io) — GANs/VAEs to generate realistic, non-overfit election data (closest to the "voters" side).

## Proposed staged roadmap

1. **Ground truth / metrics:** utilitarian winner (sum of utilities) as "best candidate"; measure SUE, the main metric (VSE is the same quantity; Bayesian regret is just an inferior form of it, don't bother), plus Condorcet efficiency and manipulation resistance. Base already in `elsim` (`utility_winner`, strategies, VSE/SUE).
2. **Ballot-type harness:** make the setup run across all the ballot types above (score, approval, ranked, cumulative, coarsened variants).
3. **Voter side, staged:** start with classical interpretable strategies (honest, approval-optimal, VFOAK, bullet voting), then add a learned/evolved strategy (CFR or evolutionary). Not a full GAN initially.
4. **Method side:** train a model to map ballots → utilitarian winner across many environments (this is `neural_network_score_ballots.py`) — the **upper bound** method.
5. **Adversarial loop:** evolve/refine both; test whether the learned method resists the learned strategy better than Condorcet/STAR/IRV do.
6. **Interpretability:** extract rules from the winning learned method (surrogate trees / SHAP / distillation) to see if it "discovered" something like STAR or a new hybrid.

## Concrete search spec (draft)

This section is the executable version of the idea above: one loop, one scoreboard. Derived from a separate instructions note that was in this folder (`elsim-voting-rule-search-instructions.md`), now merged here. Treat everything in it as a proposal to be revised as results come in, not a fixed rule.

**Goal:** find a voting system that beats every human-designed system on Social Utility Efficiency (SUE), the headline metric, with Condorcet efficiency (CE) as the secondary check. The trained system is a **performance ceiling and baseline**, not the deliverable. It does not need to be interpretable; later work extracts interpretable rules that approach it. Seed it from scratch rather than from plurality/Borda/IRV — existing systems are comparison baselines only, so that anything found is genuinely new.

### The two learning parties

1. **Voting system** — a neural network mapping ballots to a winner.
   - Train it to maximize the target metric *against adversarial voters*.
   - Make the search space large: randomness, non-linearity, non-monotonic behavior, treating different voters differently are all allowed.
   - Reasonable structure: input = ballot profile (plus voter features in some scenarios), output = winner distribution or per-candidate score, with a sampling layer for stochasticity. Constrain nothing beyond what the metric requires.
   - Score stochastic rules by expected performance over enough Monte Carlo samples, not by one draw.

2. **Voter strategies** — the adversarial side. Two workable approaches, in increasing order of cost:
   - **Plain numpy search** (suggested starting point): evolutionary search or best-response enumeration. The distortion strategy space is small, so direct search is simpler, faster, and interpretable.
   - **Neural network** (the original GAN picture): useful if the strategy space turns out to be large or continuous, but it doubles the tuning burden and loses interpretability.

### Scenario axes (run all)

Voter information structure:

- **A. Homogeneous** — all voters share one strategy that evolves over time; no polling, no collusion. Simplest case, run it first.
- **B. Polling-informed** — voters observe aggregate polling of how others vote, then adapt.
- **C. Colluding** — voters communicate and coordinate their distortion.
- **D. Independent** — each voter has its own evolving strategy.

Ballot type: cross with the list in "Ballot types" above (score, approval, ranked, cumulative, pairwise, score + approval threshold, coarsened variants).

### Training loop (per scenario)

1. Hold ballot type and voter structure fixed.
2. Evolve/learn the voter strategy to *maximize* distortion-induced advantage.
3. Train the rule network to maximize the target metric against those voters.
4. Alternate until neither side improves — approximately a Nash equilibrium of the adversarial game.
5. Record final SUE and CE.

If training diverges or oscillates, reduce both sides' learning rates symmetrically rather than freezing one side.

### Scoring and comparison

- Primary metric: **SUE** — the number that decides whether a system won. Secondary: **Condorcet efficiency**, which catches whether the system is throwing away Condorcet winners on the way to utility.
- Every system, trained or conventional, gets evaluated on the same metrics against a voter population it was **not** trained on. Hold out at least a fresh set of voter preferences, and ideally a slightly different voter model, so nothing is just a metric maximizer on its own training distribution.
- Baselines to score alongside, for comparison only: plurality, approval, score, IRV, Borda, Schulze/Condorcet.
- Deliverable: a table ranking every scenario's trained system against each other and the human-designed baselines, stating which ballot type + rule combination wins overall.

### Practical notes

- Voter preferences come from the `elsim` Monte Carlo generator, as they already do.
- Log seeds, hyperparameters, and per-round metric values so equilibria are reproducible.
- Store results as CSV in the repo, so runs are comparable later.
- Report every scenario, including ones that look unpromising early — a negative result on a ballot type is part of the expressiveness-vs-manipulability answer.
- Don't claim a win without the held-out evaluation above.

## Open questions for the design

- **Manipulability across ballot types** — how to measure it systematically and compare (the central new axis).
- **Variable `n_voters` / `n_cands`** — the "variable input/output sizes" problem (arxiv 1506.03134). Fix sizes, or use attention/pooling.
- What exactly the method network inputs are per ballot type (how to encode ranked / approval / cumulative ballots uniformly for a network).

## Files

- `examples/ann_score_ballots/legacy_tf_starter.py` — the 2022 TensorFlow sketch from the `machine_learning` branch, kept for reference only. It is score-ballots-only and uses `tf.keras`; do not resurrect it.
- `docs/ann-score-ballot-voting.md` — this document. It supersedes the standalone `elsim-voting-rule-search-instructions.md` note that used to sit beside it (content folded into "Concrete search spec" above).
