# Application experiment runner

The runner executes a fixed list of real tasks. It does not synthesize missing
tasks, choose a replacement language model, or turn a development score into
an independently verified outcome.

## Configure and run

Copy `configs/runner.template.json`, add audited task JSON files, and select an
available model profile. An empty task list is intentionally not runnable.
Each task entry may be a path relative to the config, or an object:

```json
{"path": "../tasks/my_task.json", "family_id": "audited-family-1", "split": "development"}
```

The task itself needs `task_id` (or `id`). An inline `task` object is also
supported for small, explicitly identified development canaries. Credentials
belong in the backend's runtime configuration, never in the manifest.
Task-level limits such as `max_steps`, `max_edit_depth`, `batch_size`, and
`top_k` belong in each task JSON. Evaluator and model configuration belongs in
`settings`; it does not silently override task fields.

```bash
python -m peppilot.experiments plan --config my_runner.json --out work/manifest.json
python -m peppilot.experiments preflight --manifest work/manifest.json
python -m peppilot.experiments run --manifest work/manifest.json --out work/runs --method mcts --max-runs 1
python -m peppilot.experiments summary --manifest work/manifest.json --runs work/runs --out work/summary
```

Use `--all` to execute all selected unfinished entries. `--resume` continues
an interrupted attempt without resetting its ledger. Completed runs are skipped.
Changed task, method, settings, limits, source code, or scientific instructions
(`AGENTS.md`) require a new manifest;
existing results are not overwritten with a different experiment.

`mode: "test"` requires an audited `family_id`, test-split tasks,
`protocol.frozen: true`, `protocol.scoring_profile_status: "paper_frozen"`, a
nonempty `protocol.calibration_id`, and a scoring profile that is not a
development profile. These fields record an actual calibration/freeze; setting
them does not perform calibration. The real backend also preflights its profile.

## Backend boundary

The default module is `peppilot.experiments.backend`. A backend exports:

```python
def preflight(spec, public_task) -> dict:
    # No model calls or expensive scientific calculations.
    return {"ready": True}

def run(ctx) -> dict:
    # ctx.spec: RunSpec; ctx.public_task: task JSON; ctx.run_dir: Path
    # ctx.ledger: shared BudgetLedger
    # ctx.checkpoint(state); ctx.load_checkpoint(); ctx.event(kind, payload)
    # Return the real result, not a fixture or a replacement method.
    ...
```

Missing data, dependencies, or model configuration should return
`{"ready": false, "code": "...", "reason": "..."}` or raise
`RunBlocked(code, reason)`. The runner records a blocked run and does not make up
a result. A backend report may include `submission`, `metrics`,
`computational_success`, and `delivery_status`. `submission` is separately
frozen before any independent final evaluation.
Controller reports also expose `execution_status`, `executor_attempts`,
`executor_failures`, and `planner_error_count`. A returned report with
`status: "planner_failed"`, `status: "executor_failed"`, or
`execution_status: "failed"` produces a failed run even when the backend
function returned normally.

Backend code owns the numerical and language-model charging. Controllers read
the ledger but do not charge the `usage` reported by an already metered tool a
second time.

## Budget accounting

```python
ticket = ctx.ledger.reserve("candidate_evaluations", 1, event_id="score-0001")
try:
    result = real_score(candidate)
except Exception:
    ctx.ledger.settle(ticket, actual=1, status="failed")
    raise
else:
    ctx.ledger.settle(ticket, actual=1, status="ok")
```

The four kinds are `candidate_evaluations`, `validation_calls`,
`proposal_attempts`, and `llm_tokens`. `remaining(kind)` and `snapshot()` are
read-only. MCTS must reserve at every actual scoring entry, including its root,
rather than charging one evaluation for an entire search. A real cache hit does
not consume a new execution charge; log the hit and separately record any
logical cost needed for an independently deployed comparison.

All operations reserve before execution. Failed executed operations still cost
their actual usage. Only confirmed unexecuted operations may be cancelled with
`actual=0, status="cancelled"`. Unknown usage retains the reservation with
`status="unknown"` and marks accounting incomplete. Actual usage above a
reservation is recorded, never clipped to the cap; an over-limit result is
marked and further work must stop. LLM adapters must reserve a justified upper
bound or report the limit's enforcement as incomplete. Do not add reasoning
token subcounts to a total that already includes them.

The JSONL ledger persists before work starts. A crash with unresolved operations
blocks automatic execution until their outcome is reconciled. An optional
`backend.reconcile(ctx)` hook may settle those operations from real receipts.
It must not assume that an interrupted external request cost nothing.
Settled operations with unknown usage also block automatic resumption. A
recorded budget overrun prevents further execution under that frozen run.

Each run is protected by a POSIX advisory file lock. Checkpoints, submissions,
and results are atomically replaced. A process crash releases the file lock
without clearing its usage history.

## Results and independent evaluation

Each run has `run.json`, `preflight.json`, `budget.jsonl`, `events.jsonl`, optional
`checkpoint.json`/`submission.json`, and `result.json`. The runner always writes
`verified_success: null`; `completed` means the backend returned without a
reported total execution failure and its resource accounting is complete.
Partial execution failures remain visible in `execution_status` and the
summary's executor/planner error counts.

An independent final evaluator, outside the agent's observable history, can
write `evaluation.json`:

```json
{
  "run_id": "the exact frozen run ID",
  "protocol_digest": "the run's frozen protocol identity",
  "status": "completed",
  "independent": true,
  "verified_success": false,
  "metrics": {}
}
```

Only test runs with completed independent outcomes contribute to the verified
success column. Development canaries remain development observations even if
their computation succeeds. The evaluator must explicitly record terminal
failures, including no submission; missing evaluations are not assumed false
or silently omitted. A method's final success rate is withheld until every
scheduled run has a final outcome.

The summary writes `runs.csv`, `methods.csv`, and `summary.json`, keeping
blocked, failed, and pending entries visible. Repeats are averaged within task,
tasks within audited family, and families receive equal weight. Paired
comparisons resample families; candidates and trajectory frames are not
independent experiment replicates. Fewer than five families are reported
descriptively without a bootstrap population interval. This is a conservative
reporting rule, not a sufficient sample-size recommendation.
