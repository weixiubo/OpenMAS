# Resources and local configuration

The installed [resource catalog](../code/core/src/openagora/resource_catalog.json)
records purposes, sources, revisions, licenses, locations, known checksums and
acquisition instructions. Offline examples and verification use packaged inputs.

Resource roots resolve from command-line options, environment variables,
local JSON, then defaults. The variables are `OPENMAS_DATA_DIR`,
`OPENMAS_MODELS_DIR`, `OPENMAS_RUNS_DIR` and `OPENMAS_EVIDENCE_DIR`.
Local configuration uses `$XDG_CONFIG_HOME/research/OpenMAS.json`, normally
`~/.config/research/OpenMAS.json`; `OPENMAS_LOCAL_CONFIG` selects another file.

```json
{
  "paths": {
    "data": "~/research/data/OpenMAS",
    "models": "~/research/models",
    "runs": "~/research/runs/OpenMAS",
    "evidence": "~/research/data/OpenMAS/evidence"
  },
  "resources": {"qwen3-vl-8b": "~/research/models/Qwen3-VL-8B-Instruct"}
}
```

`OPENMAS_RESOURCE_QWEN3_VL_8B` overrides that catalog item's diagnostic path.
Experiment execution uses the explicit `model_path` in its configuration,
such as `{models}/Qwen3-VL-8B-Instruct`. Public paths support `{data}`,
`{models}`, `{runs}` and `{evidence}`; other relative paths resolve from the
configuration file.

Local inference requires the `inference` dependency group, a selected model
checkpoint and task images. [model_sources.json](model_sources.json) contains
recorded Qwen3-VL file identities. Obtain image datasets and model files under
their upstream terms, then run `openagora doctor --config FILE` before the
configured stage. OpenAI clients use the separate `services` group.

`doctor` reports `present_unverified` for a resource whose presence is known
but whose content has no matching catalog checksum. A null checksum denotes
unspecified identity. Experiment manifests bind the actual selected inputs.
Diagnostics inspect files and configuration without loading models or starting
services. For EGOR stages, they check that images referenced by pending tasks
in the selected subset are present.

### Pin task images and checkpoint files for resumption

The resume manifest binds the task-list file, other configured input files,
and the run configuration. It does not automatically hash the image files
referenced by the task list or the contents of the model directory.
`model_revision` records the selected revision label; it does not verify the
files at `model_path`.

If these files can change in place, include their expected SHA-256 digests
in the stage configuration's `input_sha256` mapping before the first run.
Use one entry per file, including every checkpoint shard and every task
image required by the run. Compute each digest from the intended file
with `sha256sum` and use the 64-character hexadecimal value. The mapping
can use the same resource roots as other paths:

```yaml
input_sha256:
  "{data}/images/example.png": "<SHA-256 of this image>"
  "{models}/example-model/model-00001-of-00002.safetensors": "<SHA-256 of this shard>"
  "{models}/example-model/model-00002-of-00002.safetensors": "<SHA-256 of this shard>"
```

Also pin the checkpoint configuration and tokenizer or processor files if
they are not stored in an immutable snapshot. Both `doctor` and `run` check
the listed files before model execution. If a file differs, restore the
original bytes or start a new run with the new inputs; do not update the
old run's expected digests to bypass the check.

## Archived research resources

The [artifact guide](ARTIFACTS.md) provides recorded research inputs,
resource configuration, file checksums and archive limitations. Use the
archive configuration for these inputs and the environment specifications
above for additional models or services.
