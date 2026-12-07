# Handoff contract of weather-kd-data (Module 1 — data-v4)

Artifacts move between members **only** through handoff manifests: small YAML files that pin a Hub repository at
an immutable commit, list checksums, and say `validated: true`. Local paths and shared folders are never used.
Schema: `wkd_data.handoff` (`wkd-handoff-v1`), identical in every repository.

## 1. Inputs

| Input | Artifact | Permission | How it enters the run |
|---|---|---|---|
| raw BDD100K | `doancuavahk/weather-kd-bdd100k-acdc` @ 40-hex commit | READ | `set: data.revision` in `configs/input.local.yaml` |
| depth model | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` @ commit | READ (public) | `set: depth.model_revision` |
| protocol | `weather-kd-experiments/configs/protocol-v4.yaml` @ commit | READ | `set: release.protocol_commit` |

There is no upstream handoff; the input lock must pin every revision to a 40-hex commit; placeholders such as `<raw-commit-sha>` make preflight fail.

Check the inputs before renting a large GPU:

```bash
cp configs/input.example.yaml configs/input.local.yaml   # fill the three commits
./scripts/preflight.sh --input-lock configs/input.local.yaml
```

`--remote` downloads `release.json` at the pinned revision and compares its sha256 (this also proves your token
can READ the input).

## 2. Output

* Artifact: `doancuavahk/weather-kd-bdd100k-acdc-processed` (dataset) : `releases/data-v4/`.
* Handoff: `handoff-data-v4.yaml`, written to `$WKD_HANDOFF_DIR/`, to the run folder, and uploaded next to the
  artifact.
* Receiver: weather-kd-teachers (Member 2) and weather-kd-weather (Member 3), in parallel.
* Checksums: `release.json`, `checksums.sha256`, every manifest, the split/partition tables, `reports/data_v4_report.json`, `reports/teacher_quota.json`, class map and preprocessing config.
* Published only after: validate_release.py (checksums, schema, partition and descendant audits, teacher quotas, fog ablation) must report `ok: true`; the handoff is refused otherwise.

Example:

```yaml
handoff_schema: wkd-handoff-v1
kind: data
protocol: weather-kd-protocol-v4
producer: weather-kd-data
producer_git_commit: <40-hex commit of this repository (clean checkout)>
class_map: bdd10-v1
artifact:
  repo_id: <repo>
  repo_type: dataset
  revision: <40-hex Hub commit of the upload>
  path: <path in repo>
  release_json_sha256: <sha256>
files_sha256:
  release.json: <sha256>
  ...
inputs:
  {}
created_at: <UTC timestamp>
validated: true
extra:
  release: data-v4
  acdc_fog_test: not_built (optional ACDC input disabled)
```

## 3. Publish

`./scripts/run_real.sh` publishes the handoff as its last step. To publish (again) by hand from a clean checkout:

```bash
python scripts/publish_handoff.py --config <config> --input-lock ... --output-path $WKD_ROOT/out/<lock-id> --release data-v4
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-data-v4.yaml --kind data --remote
```

Send the file (or its Hub URL) to the receiver. Never edit a published handoff: publish a new one.
