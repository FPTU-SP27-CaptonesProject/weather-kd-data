# weather-kd-data — Module 1: frozen data release `data-v4` (protocol v4)

**Owner:** Member 1. Clone **only this repository**; everything you need to go from the raw dataset to a
published, validated `data-v4` release and its handoff is here.
Vast.ai details: [docs/VASTAI.md](docs/VASTAI.md). Handoff contract: [docs/HANDOFF.md](docs/HANDOFF.md).

## 0. data-v6 (protocol v6) — read-only profile

`data-v6` is **not built by this module**. It is built by the WAMTD hub (`tools/datasets`: `wkd_datasets.split`,
`fogsynth`, `release_v6`) and published in the same processed repo under `releases/data-v6` (tag `data-v6`).
This module only reads it:

- `wkd_data.constants.PROFILES["v6"]`: protocol `weather-kd-protocol-v6`, class map `car2-v1`
  (`Car`, `LargeVehicle`), manifest schema `wkd-manifest-v6`, sources bdd100k / soda10m / stf / muses (pools)
  and acdc (test only), teacher partitions `teacher_{benign,rain,snow,fog}`, student partition `student`,
  box-aware synthetic fog (`fog_variant: box_depth`, `synthetic_method: box_fog`, train only), no mixed weather.
- `DataRelease.check_profile("v6", input_size, allow_fixture)` replaces `check_compat(CLASS_MAP_VERSION, ...)`
  in a module that reads `data.profile` from its config; `DataRelease.teacher_partitions` replaces
  `POOL_BRANCH` lookups. The smoke fixture is still a v4 release and stands in for any profile with
  `allow_fixture=True`.
- `wkd_data.schema.validate_row_v6` / `validate_rows(rows, "v6")` check v6 rows.
- Manifests: `teacher_{benign,rain,snow,fog}_{train,val}`, `student_{train,val}`,
  `weather_multilabel_{train,val}`, `test_{benign,rain,snow,fog}`, `test_acdc_{fog,night,rain,snow}`,
  `test_bdd_undefined`, `test_compound_weather_real`.

The v4 builder below is unchanged.

**Self-collected weather videos:** [tools/video_labeler](tools/video_labeler/README.md) is a local tool to cut frames,
review them, fix boxes and export YOLO labels. It does not change any release.

## 1. Purpose and scope

Builds the audited, versioned, **self-contained** `data-v4` release that every other module consumes. It also
ships the shared toolkit `wkd_data` (class map, weather protocol, release contract, pinned Hub access, YOLO26
inference protocol, evaluator, and the handoff / run-transaction / preflight tools used by all five repos).
This is the **only** repository that creates or alters data-derived images, labels and manifests.

* **Annotations:** detection boxes and metadata are parsed from `bdd100k_labels_images_{train,val}.json` only
  (`name`, `attributes.weather/scene/timeofday`, `labels[].category`, `labels[].box2d`). No external detection
  archive is read. Class map `bdd10-v1`; dropped labels are counted per reason.
* **Weather protocol:** `clear` / `partly cloudy` / `overcast` → `benign`; `rainy` → `rain`; `foggy` → `fog`;
  `snowy` → `snow`; `undefined` → locked OOD test only; missing / other → excluded (counted). Multi-hot order
  `[benign, rain, fog, snow]`.
* **Splits before synthesis:** BDD train → train/val by source video; BDD val → locked test. Each train/val
  source gets exactly one role pool (`benign_*`, `clear_fog_*`, `rain_*`, `raw_fog_*`, `snow_*` ×
  `teacher`/`student`); teacher and student pools are source-disjoint per condition, and every synthetic
  descendant stays in its parent's pool, branch and split.
* **Offline synthesis (depth fog only):** teacher fog from `clear_fog_teacher_source`; student fog, rain+fog and
  snow+fog from the student pools; synthetic rain+fog / snow+fog tests from held-out parents. Teachers never get
  mixed weather.
* **Manifests:** `teacher_{benign,rain,fog,snow}_{train,val}` (equal quota `N = min(available)`; T_benign
  stratified; T_fog raw fog first, depth fog fills), `student_{train,val}`, `student_train_nomix` (E0),
  `weather_multilabel_{train,val}`, `student_train_fog_{none,random,depth}`, locked tests `bdd_test`,
  `bdd_real_fog_test`, `synthetic_{rain,snow}_fog_test`, `undefined_weather_ood_test`, optional `acdc_fog_test`.

## 2. Inputs and permissions

| Input | Exact value | Permission |
|---|---|---|
| Raw dataset | `doancuavahk/weather-kd-bdd100k-acdc` @ **40-hex commit** | HF READ |
| Required raw files | `bdd100k_images_100k.zip`, `bdd100k_labels_images_train.json`, `bdd100k_labels_images_val.json` | — |
| Optional ACDC fog | ACDC images + ACDC detection GT, read only when `acdc_fog_test.enabled: true` (external fog **evaluation** only) | HF READ |
| Depth model | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` @ commit | public |
| Protocol | commit of `weather-kd-experiments/configs/protocol-v4.yaml` | GitHub READ |

The three commits go into `configs/input.local.yaml` (copy of [configs/input.example.yaml](configs/input.example.yaml),
git-ignored). Placeholders make `preflight.sh` fail.

## 3. Outputs and receivers

| Output | Where | Receiver |
|---|---|---|
| `releases/data-v4/` (images, labels, manifests, reports, `release.json`) | `doancuavahk/weather-kd-bdd100k-acdc-processed` (dataset, WRITE) @ upload commit, tag `data-v4` | — |
| `handoff-data-v4.yaml` | `/workspace/handoffs/`, the run folder, and next to the release on the Hub | **Member 2** (teachers) and **Member 3** (WeatherNet), in parallel |

## 4. Vast.ai prerequisites

* Your own Linux GPU instance (PyTorch CUDA template), SSH access, and a persistent volume mounted at
  `/workspace` — see [docs/VASTAI.md](docs/VASTAI.md).
* `HF_TOKEN` exported in the shell: READ on the raw repo, WRITE on the processed repo. Never commit it.
* `WKD_GITHUB_ORG` only for the clone below (this module installs no other team repository).

Environment (same matrix in every module README):

| Component | Version | Pinned in |
|---|---|---|
| Image | Vast.ai PyTorch (CUDA) template; record its digest in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17 (template CUDA build) | `pyproject.toml` |
| Ultralytics | 8.4.228 (Modules 2, 4, 5) | `pyproject.toml` |
| huggingface_hub | ≥ 0.24, < 2 | `pyproject.toml` |
| transformers (depth) | ≥ 4.45, < 5 | `[depth]` extra |
| `wkd_data` | this repository, tag `v4.0.0` | `requirements-org.txt` downstream |

## 5. Quick start (empty instance)

```bash
export WKD_GITHUB_ORG=...                 # GitHub org of the team (root README, "Repositories")
mkdir -p /workspace/weather-kd-data && cd /workspace/weather-kd-data
git clone https://github.com/$WKD_GITHUB_ORG/weather-kd-data.git && cd weather-kd-data
git checkout v4.0.0                       # or the commit your team pinned
cp .env.example .env                      # paths only
export HF_TOKEN=...                       # this shell only
./scripts/bootstrap_vast.sh               # venv, install, import test
cp configs/input.example.yaml configs/input.local.yaml && nano configs/input.local.yaml
```

## 6. Smoke test (before any real run)

```bash
./scripts/run_smoke.sh        # unit + v4 policy tests, full build/validate of a toy fixture (no token, CPU ok)
```

## 7. Real run, checkpoint / resume, upload

```bash
./scripts/preflight.sh --input-lock configs/input.local.yaml            # token, CUDA, pins, raw files, disk estimate
./scripts/run_real.sh  --input-lock configs/input.local.yaml --dry-run  # counts only, writes nothing
./scripts/run_real.sh  --input-lock configs/input.local.yaml [--profile rtx-4090]
```

`run_real.sh` is one transaction recorded in `/workspace/weather-kd-data/runs/<run-id>/run.json` (command, git
commit, GPU, `pip freeze`, copy of the input lock):

1. `preflight` — stops before anything starts if a pin, the token, CUDA or the disk estimate fails;
2. `build` — parse, split, partition, depth + offline fog, manifests, audits (output in `out/<lock-id>/`);
3. `validate` — `validate_release.py` must report `ok: true`;
4. `upload` — to the processed repo (refused without a passing validation);
5. `handoff` — `publish_handoff.py` writes and uploads `handoff-data-v4.yaml`, then `SUCCESS` is written.

**Resume:** if the instance stops, run the same command with `--resume`. Completed steps are skipped; the
build continues from its synthesis log (one record per source image), so depth maps are not recomputed.
`--new-run` starts over in a new transaction. `./scripts/status.sh` prints the last step and the resume command.

## 8. Verify and hand off

```bash
python -m wkd_data.handoff validate --input /workspace/handoffs/handoff-data-v4.yaml --kind data --remote
```

What was checked before the handoff could be published: `validate_release.py` (checksums, schema, protocol v4,
partition + descendant audits, teacher single-condition checks and quotas, WeatherNet = student distribution,
fog ablation, YOLO labels, file existence), `reports/data_v4_report.json` (counts by raw/protocol weather,
per-manifest boxes and classes, teacher quota, overlap and parent/split audits, real:synthetic fog ratio, mixed
counts, invalid annotations), and the Hub revision. Send `handoff-data-v4.yaml` to Members 2 and 3.

## 9. Troubleshooting and safe cleanup

| Symptom | Fix |
|---|---|
| `PREFLIGHT FAILED` | fix every `[FAIL]` line (pins in `input.local.yaml`, `HF_TOKEN`, disk) |
| `UnpinnedRevisionError` / placeholder in a pin | put 40-hex commits in `configs/input.local.yaml` |
| `RawFileError` | the raw revision must contain the image zip and both BDD JSON files (and the ACDC files if enabled) |
| `PartitionConfigError` | a partition rule mixes conditions or lacks a teacher or student pool |
| `SynthesisPolicyError` | a synthesis entry is not fog, targets a teacher pool other than `clear_fog_teacher_source`, or fogs fog/undefined sources |
| `unfinished run ... exists` | `--resume` (same lock) or `--new-run` |

Cleanup: only after `SUCCESS` **and** the remote handoff validation above, delete `out/<lock-id>/_work/` and the
raw zip from `hf-cache/`. Never delete anything on the Hub.

**Licence:** BDD100K and ACDC must not be redistributed. Keep both dataset repos private or gated.
