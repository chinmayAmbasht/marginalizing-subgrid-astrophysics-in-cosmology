// The rounds workflow of the agentic loop: the script that ran the search reported in the paper.
//
// What it does: in every round it asks one agent for the loop's state (agentic_loop/loop_state.py: the parent
// equation, the best record so far, and the budget used), then three lane agents (A, B, C) each write one proposal
// for a change to that parent on a shared board (agentic_loop/harness/proposals/), and then three more agents read
// all proposals, resolve overlaps, and submit one trial each to the harness (agentic_loop/evaluate_v4.py). The
// agents follow agentic_loop/brief.md and its round addendum agentic_loop/brief_rounds.md. The prompt strings below
// are the ones the agents received; they are kept as run.
//
// What is needed to run it:
//   - an agent runtime that executes workflow scripts of this form: an ES module with top-level await and a
//     top-level return, given the functions agent(prompt, {label, phase, schema, effort}) (starts one LLM agent
//     with shell and file access in the repository and returns its answer as an object of the given JSON schema,
//     or null if it fails), parallel(list of functions) (runs them at the same time and returns their results in
//     order), phase(title) and log(message) (progress display), and the object args (optional arguments:
//     args.start_round, and args.finish to complete an interrupted round, described below). The script does not
//     run under plain node.
//   - the Python environment of the repository (README), with PYTHONPATH=.:base_engine, and the CAMELS data that
//     the harness reads.
//   - a fresh harness: agentic_loop/setup_loop_v4.py writes agentic_loop/harness/ (seeds, gate, empty notebook),
//     agentic_loop/brief.md and agentic_loop/workflow_rounds.js from agentic_loop/brief_template.md and
//     agentic_loop/workflow_rounds_template.js, with this clone's path and Python interpreter filled in. The clone
//     ships the recorded run in agentic_loop/harness/, agentic_loop/submissions/ and agentic_loop/scratch/; move
//     these three folders out of the clone first (setup_loop_v4.py refuses to overwrite a harness that already has
//     trials).
//   - time: each trial takes 2-6 minutes on a cluster node with tens of worker processes (V4_WORKERS); the
//     recorded run made 65 trials in 22 rounds.
//
// This file is the workflow as it ran. Its repository path is replaced by the placeholder '<repository root>' and
// its interpreter by 'python'; setup_loop_v4.py overwrites it with a filled copy of the template, whose only other
// difference is the budget (60 successful trials there; the recorded run was allowed 65).

export const meta = {
  name: 'pspace-run-v4-perbox-rounds',
  description: 'agentic_loop: rounds of 3 lanes that propose different changes to one shared parent (lane A combines improving siblings), cross-talk on a proposal board, then submit; score = per-box evidence',
  phases: [
    { title: 'State', detail: 'read the best record (seeds and full-ladder trials) and n_used at the start of each round' },
    { title: 'Propose', detail: 'pass 1: each lane writes one proposal on the shared parent (no submission)' },
    { title: 'Submit', detail: 'pass 2: each lane reads all proposals, resolves overlaps (A, B, C), submits one trial' },
  ],
}

// The repository path and the Python interpreter (placeholders here; setup_loop_v4.py writes the filled values).
const REPOSITORY_ROOT = '<repository root>'
const PYTHON = 'python'
const RUN = 'agentic_loop'
const ALL_LANES = ['A', 'B', 'C']
const BUDGET = 65                        // run not extended (T63 reported as the same equation as T56)
const MAX_ROUNDS = 30                    // 60 / 3 = 20 rounds, plus slack for rejections and harness errors
const MAX_EMPTY_ROUNDS = 2               // stop after this many rounds in a row without a single trial

const STATE_SCHEMA = {
  type: 'object',
  properties: {
    best_trial: { type: 'string', description: 'id of the best record (a trial T## or a seed S#)' },
    best_logZ_box: { type: 'number' },
    n_used: { type: 'number' },
    budget: { type: 'number' },
  },
  required: ['best_trial', 'best_logZ_box', 'n_used', 'budget'],
}

const STATE_PROMPT = `Run exactly this one command and nothing else (read no files, change nothing): cd "${REPOSITORY_ROOT}" && "${PYTHON}" ${RUN}/loop_state.py
It prints one JSON line. Return its best_trial, best_logZ_box, n_used and budget.`

const PROPOSAL_SCHEMA = {
  type: 'object',
  properties: {
    proposal_file: { type: 'string', description: 'path of the proposal file written, or "none"' },
    idea: { type: 'string', description: 'the change to the parent, one sentence' },
    predicted_logZ_box: { type: ['number', 'null'] },
    budget_exhausted: { type: 'boolean' },
  },
  required: ['proposal_file', 'idea', 'budget_exhausted'],
}

const TRIAL_SCHEMA = {
  type: 'object',
  properties: {
    trial: { type: 'string', description: 'trial id printed by the harness, e.g. T23, or "none"' },
    status: { type: 'string', description: 'PRESENTABLE, SCORED, SCREENED, GATE 0 FAIL, REJECTED, HARNESS ERROR, or BUDGET EXHAUSTED' },
    logZ_box: { type: ['number', 'null'] },
    chi2_mean: { type: ['number', 'null'] },
    chi2_std: { type: ['number', 'null'] },
    decision: { type: 'string', description: '"kept" or "changed to <idea> because it overlapped <lane>"' },
    budget_exhausted: { type: 'boolean' },
    summary: { type: 'string', description: 'one line: the form idea and the lesson' },
  },
  required: ['trial', 'status', 'decision', 'budget_exhausted', 'summary'],
}

function roundTag(round) {
  return String(round).padStart(2, '0')
}

function commonHeader(round, lane, lanes, parent) {
  return `ML4PS loop agent brief — you are a round agent: round ${round}, lane ${lane} (lane tag "${lane}"), parent ${parent.trial} (logZ_box ${parent.logZ_box}).
Lanes in this round: ${lanes.join(', ')}.

Read and follow exactly the brief at ${REPOSITORY_ROOT}/${RUN}/brief.md together with its round addendum ${REPOSITORY_ROOT}/${RUN}/brief_rounds.md. They define where you may read and write (only the places they list; every tool call is audited), the Python to use, the form rules, the gates, the lock (trials run one at a time; wait, never kill a harness run) and how to run the harness submission in the background. Work from the root ${REPOSITORY_ROOT}.

Before anything else, read ${RUN}/harness/trial_state.yaml if it exists. If n_used >= budget, do nothing else and return with budget_exhausted true.`
}

function combineInstruction(lane, siblings, parent) {
  if (lane !== 'A' || siblings.length === 0) {
    return ''
  }
  const listed = siblings.map(sibling => `${sibling.trial} (round ${sibling.round}, lane ${sibling.lane}, +${sibling.gain.toFixed(1)} over its parent ${sibling.parent})`).join('; ')
  return `
COMBINE RULE (brief_rounds.md): the previous round had improving siblings besides the parent: ${listed}. Your idea this round is the combination: ${parent.trial} plus each sibling's change to its parent (read their proposal files and notebook sections). Drop a change only if your probes show it does not stack, and say so under evidence.
`
}

function proposalPrompt(round, lane, lanes, parent, siblings) {
  return `${commonHeader(round, lane, lanes, parent)}
${combineInstruction(lane, siblings, parent)}
You are the PASS 1 (proposal) agent of your lane. Pick ONE change to the parent ${parent.trial} (lane A: the combination, if the combine rule above applies), check it with probes if you wish (brief limits: at most 2 Python processes, 2 threads each; scratch files only under ${RUN}/scratch/${lane}/), and write your proposal file ${RUN}/harness/proposals/round_${roundTag(round)}_${lane}.md in the format of brief_rounds.md (parent, idea, expression, prediction, evidence, runner-up). The other lanes are writing their proposals at the same time; their files may appear on the board while you work, and you may read them to avoid choosing the same idea. Do NOT submit to the harness and do NOT write to submissions/ or the notebook. Keep this pass to about 30 minutes of work. Return the structured result.`
}

function submissionPrompt(round, lane, lanes, parent) {
  const boardFiles = lanes.map(other => `${RUN}/harness/proposals/round_${roundTag(round)}_${other}.md`).join(', ')
  return `${commonHeader(round, lane, lanes, parent)}

You are the PASS 2 (decide and submit) agent of your lane. All proposals of this round are on the board: ${boardFiles}. Read all of them (one may be missing if its proposal agent failed; if yours is missing, make your own proposal on the parent now, distinct from the others, and write your proposal file first). Then follow brief_rounds.md "Pass 2": the distinctness check (overlaps resolved in lane order A, then B, then C), use of the other lanes' findings without adopting their change, then the notebook section (heading "## ${lane} R${round} parent ${parent.trial} <date time> — next trial"), the submission JSON, ONE submission, and the outcome in the notebook. Append your decision line to your proposal file. Return the structured result (trial id, status, logZ_box or null, chi2 mean and std, decision, budget_exhausted, one-line summary).`
}

let emptyRounds = 0
let siblings = []
const history = []
let firstRound = args.start_round || 1

// Optional: finish an interrupted round (pass 2 only) before the loop, e.g. after a lost login.
// args.finish = { round, parent: {trial, logZ_box}, done: [{lane, trial, logZ_box}], lanes: [lanes still to submit] }
if (args.finish) {
  const finish = args.finish
  const allLanes = ALL_LANES.slice(0, finish.done.length + finish.lanes.length)
  const resumeNote = `\n\nRESUME NOTE: this round's pass 2 was interrupted (the session lost its login). Your lane may already have appended its notebook section and written its submission JSON without submitting. Check trial_state.yaml first: if your submission is not yet a trial, submit it ONCE (do not redo the probes), then record the outcome in the notebook; if it is already a trial, only record the outcome. Lanes already submitted this round: ${finish.done.map(entry => `${entry.lane} -> ${entry.trial} (${entry.logZ_box})`).join('; ')}.`
  phase('Submit')
  const finishResults = await parallel(finish.lanes.map(lane => () =>
    agent(submissionPrompt(finish.round, lane, allLanes, finish.parent) + resumeNote, { label: `R${finish.round} ${lane} submit (resume)`, phase: 'Submit', schema: TRIAL_SCHEMA })))
  const improving = finish.done
    .filter(entry => entry.logZ_box > finish.parent.logZ_box)
    .map(entry => ({ trial: entry.trial, round: finish.round, lane: entry.lane, parent: finish.parent.trial, gain: entry.logZ_box - finish.parent.logZ_box }))
  finish.lanes.forEach((lane, index) => {
    const result = finishResults[index]
    if (!result) {
      log(`R${finish.round} ${lane} (resume): submission agent returned nothing`)
      return
    }
    history.push({ round: finish.round, lane, parent: finish.parent.trial, ...result })
    log(`R${finish.round} ${lane}: ${result.trial} ${result.status} logZ_box ${result.logZ_box ?? 'none'} (${result.decision})`)
    if (typeof result.logZ_box === 'number' && result.logZ_box > finish.parent.logZ_box) {
      improving.push({ trial: result.trial, round: finish.round, lane, parent: finish.parent.trial, gain: result.logZ_box - finish.parent.logZ_box })
    }
  })
  siblings = improving.length >= 2 ? improving : []
  firstRound = finish.round + 1
}

for (let round = firstRound; round < firstRound + MAX_ROUNDS; round++) {
  phase('State')
  const state = await agent(STATE_PROMPT, { label: `R${round} state`, phase: 'State', schema: STATE_SCHEMA, effort: 'low' })
  if (!state) {
    log(`round ${round}: state check failed; stopping`)
    break
  }
  const parent = { trial: state.best_trial, logZ_box: state.best_logZ_box }
  const nUsed = state.n_used
  siblings = siblings.filter(sibling => sibling.trial !== parent.trial)
  const lanesLeft = Math.min(ALL_LANES.length, BUDGET - nUsed)
  if (lanesLeft <= 0) {
    log(`budget reached: ${nUsed}/${BUDGET} successful trials`)
    break
  }
  const lanes = ALL_LANES.slice(0, lanesLeft)
  log(`round ${round}: parent ${parent.trial} (${parent.logZ_box}), lanes ${lanes.join(', ')}, ${nUsed}/${BUDGET} used` +
      (siblings.length ? `; lane A combines ${siblings.map(sibling => sibling.trial).join(', ')}` : ''))

  phase('Propose')
  const proposals = await parallel(lanes.map(lane => () =>
    agent(proposalPrompt(round, lane, lanes, parent, siblings), { label: `R${round} ${lane} propose`, phase: 'Propose', schema: PROPOSAL_SCHEMA })))
  if (proposals.some(proposal => proposal && proposal.budget_exhausted)) {
    log(`round ${round}: a proposal agent reports the budget exhausted`)
    break
  }
  lanes.forEach((lane, index) => log(`R${round} ${lane} proposal: ${proposals[index] ? proposals[index].idea : 'none (agent failed)'}`))

  phase('Submit')
  const results = await parallel(lanes.map(lane => () =>
    agent(submissionPrompt(round, lane, lanes, parent), { label: `R${round} ${lane} submit`, phase: 'Submit', schema: TRIAL_SCHEMA })))

  let trialsThisRound = 0
  let budgetExhausted = false
  const improving = []
  lanes.forEach((lane, index) => {
    const result = results[index]
    if (!result) {
      log(`R${round} ${lane}: submission agent returned nothing`)
      return
    }
    history.push({ round, lane, parent: parent.trial, ...result })
    log(`R${round} ${lane}: ${result.trial} ${result.status} logZ_box ${result.logZ_box ?? 'none'} (${result.decision})`)
    if (/^T\d+/.test(result.trial || '')) {
      trialsThisRound += 1
    }
    if (typeof result.logZ_box === 'number' && result.logZ_box > parent.logZ_box) {
      improving.push({ trial: result.trial, round, lane, parent: parent.trial, gain: result.logZ_box - parent.logZ_box })
    }
    if (result.budget_exhausted || result.status === 'BUDGET EXHAUSTED') {
      budgetExhausted = true
    }
  })
  siblings = improving.length >= 2 ? improving : []          // the best one becomes the next parent; the others are combined in

  if (budgetExhausted) {
    log(`round ${round}: budget exhausted`)
    break
  }
  emptyRounds = trialsThisRound === 0 ? emptyRounds + 1 : 0
  if (emptyRounds >= MAX_EMPTY_ROUNDS) {
    log(`stopping: ${emptyRounds} rounds in a row without a trial`)
    break
  }
}

const scored = history.filter(entry => typeof entry.logZ_box === 'number').sort((first, second) => second.logZ_box - first.logZ_box)
return { top: scored.slice(0, 10), all: history }
