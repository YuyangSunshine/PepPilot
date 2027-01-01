# PepPilot design-loop development experiments

This package implements the first development stage of the application-driven
agent study. It adds a task-local controller, shared execution budgets, five
method interfaces, real source-qualified starting complexes, and a resumable
runner. Main-paper evaluation and remote jobs are not represented as completed.

## Current execution status

- Six experimental complexes are prepared across **four** target families.
- Four local CPU canary runs completed on 5XN3 and 2QKI: fixed policy and one-shot
  MCTS, each with B4/Q1, four conformers per evaluation and one design repeat.
- Every run used exactly four candidate evaluations and one in-loop validation;
  all four budget ledgers are complete. No model tokens were used.
- The latest recorded check covers 44 tests for the new controller, data and
  runner paths, plus two existing search regression tests.
- Full PepPilot, same-tools history/ReAct and independent Best-of-N have real
  LLM interfaces, but have **not** run against a model service in this session.
- No remote server or GPU job has been started. A server connection and pinned
  model endpoint are still needed.
- Zero final test tasks have been curated or frozen. No independently verified
  scientific success rate or affinity improvement is claimed.

The compact execution receipt is
[`data/development_canary_summary.json`](data/development_canary_summary.json).
The B4 canary uses less than one ordinary B8 search batch, so it is not a
meaningful fixed-policy-versus-MCTS performance comparison. Its purpose is to
check real execution, preserved chemistry, artifact production and accounting.

## Implemented agent loop

The planner receives a frozen task and current observations, chooses a search,
validation, retry or finish action, and reads the resulting scientific feedback
before choosing again. The executor owns all actual work and costs.

- `peppilot` organizes observations into explicit design state.
- `react` receives the same action tools, domain instructions and observations
  as a chronological history. This is the same-tools development baseline.
- `best_of_n` uses the same LLM for independent direct peptide proposals without
  earlier design scores, followed by fixed validation and ranking.
- `fixed_strategy` uses the common searcher in a fixed batch schedule.
- `mcts` spends its search allowance in one call, then uses the common validation
  allowance. The current searcher is the verified main-branch PUCT/UCB1 engine;
  no unmerged EHVI contribution is silently incorporated.

The controller preserves an explicit empty submission. An interrupted run keeps
already spent costs and recovers persisted observations into its archive. Unknown
external charges require reconciliation; automatic retry is disabled for model
requests. Current `repair` means rerunning failed computation, not an implemented
coordinate-repair algorithm.

## Development evaluator scope

`reference_pose_development` compiles the exact BILN graph, generates fixed-size
RDKit conformer ensembles, saves an SDF, checks its graph and coordinate-derived
stereochemistry, and aligns a common subgraph to the observed lead. It reports
receptor-contact retention and clashes as continuous diagnostics. This is **not**
a docking affinity score or a qualified binding-pose prediction. Free-conformer
alignment can produce serious clashes, including for a known lead; the metrics
must be calibrated before being used in a main evaluation.

Its public development proxy is 0.4 times the native RDKit score, 0.4 times
reference residue-contact recall and 0.2 times an exponential clash penalty.
All methods use the same profile. These weights are a development configuration,
not a claim of an optimized or biologically validated objective. The Q operation
is a different-seed conformer replicate, not blinded terminal validation or MD.

The general-source profile preserves disulfides and head-to-tail links through
the canonical compiler. It does not route them through the thioether-specific
pocket builder. Source-material readiness and backend execution qualification
remain separate. [DATA_AUDIT.md](DATA_AUDIT.md) records the actual chemistry,
chain choices, exclusions and remaining test-set work.

## Install and prepare on a server

Use an isolated checkout and environment. The supplied bootstrap installs the
recorded Python 3.12 CPU dependencies in `.venv-experiments`; it does not modify
system Python, Docker, an existing model service or a production MD environment.

```bash
git checkout experiment/agent-loop-dev
bash examples/icml2027/deploy/bootstrap.sh
.venv-experiments/bin/python examples/icml2027/prepare_tasks.py --fetch
```

`--fetch` retrieves only the pinned public CycPepBenchmark input files. Raw and
derived scientific inputs stay in ignored directories and can be reconstructed.
Run the read-only host inventory independently when using an existing environment:

```bash
python examples/icml2027/deploy/preflight_host.py
```

It prints package/resource information and whether model configuration variables
exist; it never prints their values or credentials.

## Run the initial CPU canary

```bash
bash examples/icml2027/deploy/run_dev.sh \
  examples/icml2027/configs/runner.canary.json \
  runs/server-canary-v1 4
```

For Slurm, after installation and data preparation, submit from the repository root:

```bash
sbatch examples/icml2027/deploy/dev_cpu.sbatch \
  examples/icml2027/configs/runner.canary.json \
  runs/server-canary-v1 4
```

This initial profile requests four CPU cores, 12 GB RAM and 45 minutes, and no
GPU. It does not start MD or download model weights. Actual server resource
availability must be read before choosing the parallelism of subsequent runs.

## Connect a real model and run development comparisons

Copy `configs/runner.dev.json` to a local configuration outside tracked files.
Set explicit `settings.llm.model` and `settings.llm.base_url` to the chosen
version and service. Keep credentials in an environment variable on the server;
`settings.llm.api_key_env` names that variable. If a local environment file is
needed, set `settings.llm.env_file` to its server path. Do not put a credential
value in a manifest, command argument, result or commit.

The model and URL must be explicit in the experiment configuration. They are
not taken from an ambient environment for a frozen experiment. The runner also
records and checks a non-secret resolved model configuration for resumed runs.
No provider fallback or local substitute is enabled. Model usage is retained as
service-reported tokens; the byte-based pre-reservation is an estimate, so a
missing usage response or an overrun is recorded and blocks further automatic
work. Token limits and provider-specific output parameters need the first real
service canary before a final protocol can be frozen.

The supplied development configuration expands to six tasks times five methods
times one repeat: **30 possible runs** at B32/Q4. Begin with a small selected
subset after the service call and physics profile have been checked. These are
development runs, not the 24-task main study or a completed experiment queue.

[RUNNER.md](RUNNER.md) documents manifest creation, selection, checkpoints,
completed-run skipping and summaries. The backend rejects the development
profiles in `mode=test`; selecting test mode alone cannot turn these proxies
into a publication endpoint.

## Remaining research work

1. Pin and test the actual model service; profile its supported sampling and
   usage reporting, and confirm the same configuration for all LLM methods.
2. Complete six-system development comparisons and inspect scientific failures,
   including the free-conformer alignment limitation.
3. Curate family-disjoint test complexes and freeze the task list. Propedia
   metadata screening is a candidate pool, not 24 qualified tasks.
4. Calibrate the independent structure endpoint with known leads and failure
   controls. Prepare production-qualified MD only after the actual environment,
   molecular parameters and resource costs are checked.
5. Prepare comparable real PAMPA query-replay campaigns; add ablations and the
   second pinned backbone after the main evaluation contract is established.
