# AGENTS.md

## Overview

`elsim` is a pure Python library for simulating elections: generate voter-candidate utilities, convert them to ballots with strategic rules, and count them with different voting methods. It is used to reproduce published voting-theory results (Merrill 1984, Weber 1977, etc.). No servers, databases, or services required. Runtime deps are NumPy and SciPy; Numba is an optional speedup.

These rules apply to anyone — human or agent — changing the code.

## Quick commands

```sh
# Install dev dependencies (editable)
pip install -e '.[test,fast]'

# Run full test suite (includes doctests; see addopts in pyproject.toml)
pytest

# Run a single test file
pytest tests/test_irv.py

# Lint (blocking — same gate as CI)
ruff check . --select=E9,F63,F7,F82
ruff check . --preview --select=E303  # PEP8 blank-line spacing

# Lint (full ruleset from ruff.toml; informational, but failures should be mentioned)
ruff check .

# Coverage report
pytest --cov=./ --cov-report html

# Run an example script
pip install -e '.[examples]'; python examples/<script>.py
```

Optional: `pre-commit install` sets up local hooks mirroring the CI lint gates (config in `.pre-commit-config.yaml`). CI is the source of truth.

## Architecture

Three-step pipeline: `elections` → `strategies` → `methods`.

- `elsim/elections.py` — generates voter-candidate utility/ranking matrices (spatial models, impartial culture, etc.)
- `elsim/strategies.py` — converts utilities to ballots (honest rankings, scores, approval strategies)
- `elsim/methods/` — one file per voting method (IRV, Borda, STAR, etc.), each exporting a function named after the method (e.g. `irv()`, `borda()`, `star()`). Winner-only functions return `int | None` (`None` on unresolved ties).

Private internal helpers live in `elsim/methods/_common.py` (Numba JIT wrappers, tally primitives, tiebreak logic). Not part of the public API.

## Boundaries

- **Never** add utility functions, plotting helpers, or analysis helpers to the public interface. `elsim/methods/__init__.py` exports voting-method functions only.
- **Never** import example-script utilities from the library. Example scripts may have their own local utility modules; the library does not depend on them.
- **Prefer the library over one-off example helpers.** If a function written inside an example script is a general concept of the pipeline (a ballot-construction strategy, an electorate generator, a counting helper), it belongs in the matching module (`elsim/strategies.py`, `elsim/elections.py`, …) with tests and a numpydoc docstring, not buried as a one-off in `examples/`. Example scripts keep only glue that is genuinely specific to that example. This does not weaken the boundary above: the library still never imports from examples.
- **Never** hand-edit generated artifacts: `docs/_autosummary/`, `htmlcov/`, `examples/results/`, coverage output. The Sphinx site builds from README + docstrings; edit those sources instead.
- **Ask first** before adding dependencies. Runtime deps are NumPy and SciPy only; Numba must stay optional (it doesn't support every platform).

## Key conventions

- **Docstrings:** numpydoc format for public API docstrings in `elsim/` (they build the Sphinx site). Test and example docstrings do not need numpydoc `Parameters`/`Returns` sections — a plain prose docstring is fine. Doctests run as part of the test suite (`--doctest-modules`) — keep them correct and deterministic (pass `random_state` in examples).
- **Match existing conventions exactly.** When changing or adding code, follow the closest existing example as precisely as possible: copy docstring wording, parameter descriptions, section structure, naming, and formatting verbatim from the nearest function of the same kind rather than paraphrasing or inventing new phrasing.
- **Numpy alias:** `elsim/elections.py` and `elsim/strategies.py` import numpy as `_np` to keep it out of the public namespace. `elsim/methods/` modules use plain `np`; exports are pinned by `__all__` in `__init__.py`, so it doesn't leak. Either way, numpy and the like must not appear in the public interface.
- **Numba:** Soft dependency. Performance paths use `@njit(cache=True, nogil=True)`. If Numba is absent, a no-op `njit` decorator is used. Check `elsim.methods._common.numba_enabled` for the flag.
- **Random state:** All public functions accept `random_state=None|int|Generator` and use `np.random.default_rng()`.
- **Unpacking:** Prefer explicit indexes (`result[0]`, `result[-1]`) over throwaway underscore variables for unused tuple values.
- **Tiebreakers:** Most methods accept `tiebreaker=None` (returns `None` on ties), `'random'`, or `'order'`.
- **Data types:** Candidates are 0-indexed integer IDs. Ballots are numpy arrays (`uint8` where possible). Rows = voters.
- **Line length:** 79 characters (PEP8).
- **Target Python:** 3.11+ (`ruff.toml` target-version).
- **Internal helper prefix:** Private functions in source modules use `_` prefix (e.g. `_tally_at_rank_idx`, `_get_tiebreak`).

## Testing notes

- CI tests across Python 3.11–3.14, with and without Numba.
- When Numba is installed, Hypothesis deadline is relaxed to 5000ms (configured in `tests/conftest.py`).
- Property-based tests use Hypothesis (`@given` with `lists(permutations(...))` for ballot generation).
- `tests/test_methods.py` has parametrized cross-cutting tests (unanimity, degenerate cases, invalid tiebreakers) that run against all methods.
- Coverage omits `tests/` directory (`.coveragerc`).

## Caveats

- When Numba is not installed, importing `elsim` emits `UserWarning: Numba not installed, … code will run slower`. This is expected and harmless.
- The first `@njit` call (especially `prange`-based Condorcet methods) triggers a compile that can take >1 s. In CI, Hypothesis deadlines are relaxed to 5000 ms (configured in `tests/conftest.py`). Locally, deterministic (non-Hypothesis) test functions run first and warm the JIT, so Hypothesis tests that follow inherit the compiled code and stay under the deadline. When adding a Hypothesis test for a method, place it after an existing deterministic test that calls the same @njit function — do not add a second Hypothesis test as the first caller.

## Before writing code

- **Don't reinvent the wheel.** Check other branches, old PRs and issues, and upstream projects first. If a working implementation exists, port it instead of writing a second, weaker one. Always give attribution and links for anything borrowed, and verify license compatibility.
- **Read the documentation** for the APIs, formats, and tools you touch before implementing.
- **Search the web for existing implementations.** When you hit a problem, check whether someone else has already solved it, and draw inspiration and precedent from similar open-source projects.
- **Prefer an existing library** over a custom implementation when it fits. **Ask first** before adding a dependency; propose it rather than silently adding one.

## Code changes

- **Keep diffs minimal and readable.** Reviewers should see only the changes the task requires. Don't move, rename, reorder, or reformat unrelated code, tests, comments, or documentation. If a move or rename is genuinely needed, do it in its own commit and explain why. Don't mix behavior changes with refactoring or renaming: combining them makes the diff unreadable.
- **Inspect the staged diff before committing.** Check `git diff --cached --stat` and the full diff for deleted tests, comments, moved blocks, and formatting-only changes. Every deletion or move must be intentional and called out in the commit message; formatting-only changes should not be mixed with behavior changes.
- **Don't rewrite or replace test files wholesale.** Keep existing test names and docstrings; update expectations minimally and append regression cases. Delete a test only when its behavior is demonstrably obsolete, and explain the deletion in the commit message.
- **Always write or update unit tests** when changing code. New functions/methods need tests; bug fixes need regression tests. **Every test function must have a docstring** explaining what behavior it verifies and why. Someone who breaks the test must be able to understand what they broke and what the intended behavior is.
- Run `pytest` before pushing. Monitor CI until it passes.
- **Verify behavior by running it**, not by reading the diff. When a change is hard to test, say so and give a manual command or example.
- **Update all affected documentation** in the same change: README, code comments/docstrings, and any guides the change affects. **Update this AGENTS.md** if the development guidelines change or there is something non-obvious that an agent needs to know in future jobs. If the project has translated READMEs, update them too when a change affects the English README.
- **Don't hand-edit generated artifacts.**
- **Never commit credentials, secrets, or agent-generated scratch files** (summary notes, chat dumps, session logs).

### Comments

- **Code comments** explain *why*: the intent, non-obvious reasoning, edge cases, and business logic. If a comment is needed to restate what the code does, rewrite the code to be clearer instead. Historical context that explains current behavior is acceptable. Remove meta-commentary about the development process (e.g., "fixing my commit according to instructions" or "now following the directions"). Keep process discussions in chat, not in comments or commit messages. Keep the author's wording while it remains accurate; edit only what the change makes wrong. Wording-only changes are churn.
- Don't delete, reword, reformat, or move comments, TODOs, or code while changing things unless the change requires it. Comments are just as important as code.

## Commits

- **Make every commit a small, self-contained, working unit that completes one coherent idea—and nothing else** (i.e., both atomic and logical). Unrelated edits belong in separate commits even when each is small (e.g. a workflow trigger change and a pytest marker are two commits). A commit's idea includes everything that supports it—its tests, documentation, and any CI/workflow changes for it—so keep those in the same commit as the code they describe, not in a later commit for a different feature, and reviewers can read commit-by-commit while `git revert <commit>` undoes one idea cleanly.
- **Fold follow-up fixes into the commit that caused the problem.** If a commit in an unmerged branch needs a small fix (e.g. it broke CI), squash that fix into the original commit with `git rebase -i` (mark it `fixup`) rather than stacking a "fix CI" commit on top. History should read as if each commit was correct the first time, so every commit is one coherent, CI-green unit.
- **Never commit agent-generated scratch files.** AI assistants sometimes write summary/status notes into the repo (e.g. `*_summary.md`, session notes, chat dumps); these are not part of the codebase and must not be committed. If one is accidentally committed in an unmerged branch, remove it from history with `git rebase -i` rather than adding a "delete file" commit that leaves an add-then-delete pair.
- **Write comprehensive commit messages.** The subject line is a concise summary; the body must explain the problem being solved, the chosen approach, and any trade-offs. Provide the *context* that makes the diff understandable—why each change exists and what it achieves. Avoid meta-commentary about the commit itself (e.g., "fixing my commit according to instructions"). Keep process discussion in chat.
- **Use Conventional Commits** (e.g., `feat:`, `fix:`, `docs:`, `test:`, `chore:`) to categorize changes and enable automated changelog generation.
- Reference related issues (`Fixes #N`, `Partially addresses #N`).
- **Authorship:** In this repo, the human is author and AI is coauthor. Use `Co-authored-by:` trailer in commit message.

## Writing commit messages and PR descriptions

Write for someone who has never opened the files, has no access to the conversation that produced the change, and will read this months later. The diff shows *what* changed; the message must supply the model of the system in which the change makes sense.

1. **Lead with the change.** One sentence: what changed and where. Then explain it properly.
2. **State the old behaviour as a spec.** What did the code assume, and what actually happens at runtime? Do not assume the reader can reconstruct it from function names or from the new code.
3. **Describe mechanisms, not verdicts.** Replace "flaky", "racy", "wrong" and "broken" with the sequence of events that produces the failure, quoting real input and output where possible. A label says something is bad; a mechanism says why.
4. **Explain how the old behaviour could look fine.** Where a false positive is possible, say what the passing case was actually measuring. That is usually the central insight, and it is the part a future reader cannot recover from the diff.
5. **Make the causal chain explicit and ordered.** Because A, B had no value; because B was absent, C could only guess. Use concrete nouns instead of "this" or "it" when the referent was a sentence or two back.
6. **Separate what changed from what deliberately did not.** Name the non-goal, and say where displaced responsibility or coverage now lives ("we no longer check X here; X is covered in Y"), so the next reader does not assume a gap.
7. **Keep it self-contained.** Describe the problem in words before citing issue or PR numbers, define terms on first use, and do not rely on the reader having followed the history. Links are supporting evidence, never the explanation: if understanding the change requires opening another issue or PR, the message is incomplete.
8. **Use prose for reasoning, bullets for parallel facts.** Complete sentences, one idea each. Length is not the constraint; clarity is. Chopping prose into Simple English does not make it clearer.

If you had to ask questions to understand your own change, those questions and their answers belong in the message.

**Template:**

```
<one sentence: what changed, and where>
<background: how the thing behaves today, in terms a newcomer can follow>
<problem: the concrete failure, with real evidence, and why it could look fine>
<change: what now happens, what deliberately does not, and where that moved>
```

## PRs and issues

- **CodeRabbit reviews each PR first** (automated code review). Address all CodeRabbit comments before flagging the PR for human review. Verify each finding against the current code before acting — some comments are stale (superseded by a later push) or out of scope (fix those in their own PR). When a thread is addressed, resolve it with an explanatory reply stating why, not silently. Each round only surfaces new or still-unresolved findings; CodeRabbit's Autofix checkboxes and Prompt-for-AI blocks are optional conveniences.
- **Always open a PR for your work.** All changes must be submitted as PRs so they can be revised independently. This applies to every agent, including cloud agents in ephemeral sandboxes: never finish a task without opening a PR, since the sandbox filesystem is lost when the session ends. Do not merge or close PRs or issues, and do not delete branches that would close PRs; leave a comment with your recommended action and let the maintainer handle it.
- **Rework an existing PR in place.** When asked to rebase or fix a PR, modify the PR's actual head branch and force-push with `--force-with-lease`—don't create a new parallel branch and point people at it. First push a backup of the head branch to the remote (e.g. `git push origin <head-branch>:backup/<head-branch>`) and confirm the backup ref exists, so the original is recoverable even if the local environment is lost; only then rewrite the branch. If anything goes wrong, restore from the backup.
- **Rebase on the default branch** when editing an existing remote branch, so it runs against the latest test suite and the merge history is less messy.
- **Prefer small, reviewable PRs.** Split large efforts into stacked PRs with a clear merge order. Each PR should have one scope; the description should list commits and what each one does so reviewers can read commit-by-commit.
- **Don't expand a PR's scope just because a reviewer pointed something out.** Reviewer comments may flag pre-existing or out-of-scope issues; if a comment isn't about code this PR changed, fix it in its own PR and rebase on top of that, rather than scope-creeping the PR under review.
- **Docstring wording and architecture changes are their own repo-wide PR.** Changing existing docstring text, docstring conventions, or the repository's structure/pipeline is not a follow-up to tack onto an unrelated PR; open a separate PR that applies the change consistently across the whole repository, not just the files the current PR touches.
- Check if there are any Issues related to the change you are making, and if so, mention it in the PR and write `Fixes #…` in the relevant commit message, so that the Issue will be auto-closed on merge.
- **PR descriptions** should stand alone for a reviewer who has not read the issue or agent chat. Use short sections: **Background** (what should work), **Problem** (what is wrong), **Visible symptoms** (what users or CI observe), **What this changes** (scope and non-goals), **Why you might not want to merge this**, **Tests** (what was added or updated). Add **Related work** only when stacked PRs or merge order matter. Split unrelated fixes into separate PRs; cross-link siblings when you do.
- **Say why the user might not want to merge it.** Every PR description must include a plain-English **Why you might not want to merge this** section, written for the person deciding whether to merge rather than for someone auditing the diff. State the tradeoffs the change accepts (a new dependency, a behavior or public-API change, extra latency, migration cost, new failure modes), what it deliberately does not handle, and any simpler or alternative ways to get the same result that were considered and why they were not chosen. If there is genuinely no meaningful downside, say so in one line rather than leaving the section out. This is the case against taking the change, not a restatement of it.

## Done checklist

- [ ] `pytest` passes locally
- [ ] Blocking lint passes (`ruff check . --select=E9,F63,F7,F82` and `ruff check . --preview --select=E303`)
- [ ] New logic has tests with docstrings
- [ ] Behavior verified (command run, tests, or a clear reason it can't be)
- [ ] Affected docs updated (docstrings, README, AGENTS.md)
- [ ] No credentials, secrets, or scratch files in the diff
- [ ] Commits are atomic and their messages explain why
- [ ] CI is green (monitor until it passes)
- [ ] PR references any related issue with `Fixes #`
