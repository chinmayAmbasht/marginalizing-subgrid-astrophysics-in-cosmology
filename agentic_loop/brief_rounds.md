# Round protocol — addendum to brief.md (v3's protocol of 2026-12-04, used from the first trial of v4)

Everything in `R/brief.md` holds (paths, data, likelihood, form rules, Gate 0, the gate, the lock, the budget, the
2-process limit). The loop runs in **rounds**. In each round, three lanes (A, B, C) work in parallel on **three
different ideas built on the same parent form**, and they talk to each other **before** anything is submitted.

## The round
- **Parent.** The workflow fixes one parent per round: the record with the highest logZ_box among the seeds and the
  trials that got the full ladder, when the round starts (`R/loop_state.py` prints it). Before the first trial it is the
  best seed. Your prompt names it (e.g. "round 3, parent T07" or "round 1, parent S2"). All three lanes modify **this**
  parent, even if a better trial appears during the round. A seed's residual table is `R/Base/residuals/<seed>.md`, a
  trial's `R/harness/residuals/<trial>.md`.
- **Pass 1, proposal (no submission).** Each lane's proposal agent reads the notebook, `trial_state.yaml` (if it exists),
  and the parent's residual table, picks **one** change to the parent, and writes it to the proposal board (below). It
  may run probes and dry runs under the brief's limits. It **must not** submit to the harness or write to
  `R/submissions/`.
- **Cross-talk.** The workflow waits until all three proposals are on the board.
- **Pass 2, decide and submit.** Each lane's submission agent reads **all three** proposals of the round, then:
  1. **Distinctness check.** Two proposals overlap if they make the same kind of change to the same part of the parent
     (e.g. both tie the same coefficient to a scale, both add a factor to the same wavenumber, or one is the other with
     a different exponent). Overlaps are resolved by lane order: A keeps its idea, B changes if it overlaps A, and C
     changes if it overlaps A or B. A lane that must change picks its own runner-up idea (listed on its proposal) or a
     new one that is clearly different from the other two, still on the same parent.
  2. **Use the others' findings.** A probe result in another lane's proposal is information you may use (e.g. a
     direction that another lane found to fall into a bad mode). You may refine your own idea with it, but you may not
     adopt another lane's change as your own.
  3. Append the notebook section, write the submission JSON, submit once, and record the outcome, exactly as the
     brief's "Submitting" describes. Your notebook heading is `## <lane> R<round> parent <id> <date time> — next trial`.

## Combine rule
- If more than one trial of the previous round improved on its own parent, the gains may come from different parts of
  the form and add up. The workflow then names, in lane A's prompt, the **improving siblings**: the previous round's
  improving trials other than this round's parent (with their gains).
- **Lane A's idea in that round is the combination:** this round's parent plus the change that each improving sibling
  made to the previous parent (read the siblings' proposal files and notebook sections). Lane A may drop a sibling's
  change if its probes show the change does not stack, and must say so under `evidence:`. Lanes B and C propose new
  ideas as usual, distinct from the combination.
- If no sibling improved, there is no combination, and lane A proposes freely like the others.

## The proposal board
- Folder `R/harness/proposals/` (you may read it, and write only your own file). The file name is
  `round_<NN>_<lane>.md` (e.g. `round_03_B.md`, round numbers with two digits).
- Contents, short:
  - `parent:` the parent id;
  - `idea:` the change, in one or two sentences, and the part of the parent it touches;
  - `expression:` the full expression, with `lin`, `nl` ranges and `features`, ready to submit;
  - `prediction:` logZ_box, the marginalized coefficient(s) and the worst suite;
  - `evidence:` what your probes showed (one to five lines), including directions that failed;
  - `runner-up:` a second, different idea on the same parent, in one sentence, in case of an overlap.
- Pass-2 agents append one line to the end of their own lane's proposal file: `decision: kept` or
  `decision: changed to <idea> because it overlapped <lane>`.

## Budget in a round
- A round never submits more trials than the budget has left: when fewer than 3 successful trials remain, the workflow
  runs only lanes A, B, … up to that number. Before submitting, check `n_used` in `trial_state.yaml`.
