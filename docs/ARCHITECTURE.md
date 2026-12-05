# Architecture

`openagora` owns domain models, negotiation, execution, caching, storage and
providers. `OpenAGORAEngine` coordinates the runtime;
`core.recording.RunRecording` manages manifests, ordered audit events,
persisted results, completion and failure. Application boundaries resolve
configuration and resources before passing validated objects to the core.

`openagora_experiments` owns experiment-specific evidence, planners, source
selection, numerical summaries and EGOR stages:

| Module | Responsibility |
| --- | --- |
| `egor.task_model` | Task schemas |
| `egor.prompts` | Answer-blind prompt construction |
| `egor.parsing` | Structured output parsing |
| `egor.model_inputs` | Tensor and image preparation |
| `egor.local_provider` | Provider lifecycle |
| `egor.job.StageConfig` | Configured stage execution |
| `egor.catalog` | Scheduler-template validation |

CAGO separates task loading, outcome validation, ridge standardization,
normal-equation construction, policy decisions and reporting. EGOR
cross-validation separates held-source fitting, operating-point summaries
and grid selection. Deterministic split selection applies eligibility,
ranking and interleaved image-unique allocation in a defined order.

The CLI exposes `doctor`, `demo`, `run --config` and `reproduce`, together
with `replay`, `eval`, `manifest verify`, `export` and `template validate`.
`replay` loads a completed run's saved result without initializing a model
provider and checks that the result belongs to the requested run.
The `eval` command processes up to `eval.sample_limit` nonblank dataset rows
in file order (40 by default). Set the limit in the run configuration. This command
supports rule-based judging only. For hybrid GAIA judging, use
`openagora_experiments.suites.gaia_mini.run_gaia_mini_ablation` instead. The
evaluation configuration, dataset, run database, and report outputs must
use distinct paths. The selected dataset rows must be present and valid
before evaluation starts; invalid input does not replace previous reports.
The `manifest verify` command also checks the manifest, event log and result
against the hashes recorded at completion. Missing or mismatched hashes prevent
a successful verification, including when comparing a second run. The `export`
command checks the saved hashes before writing a bundle and leaves an existing
bundle unchanged if validation fails.
CLI modules adapt files and options into domain objects. Optional experiment
imports occur when a command selects them.

Stage manifests bind source, parameter and input identities. Regression
comparisons use original producer modules listed in
`tests/reference/MANIFEST.json`. Scientific evidence is packaged separately
from executable runtime logic and verified by the reproduction command.
