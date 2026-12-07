"""DATASET_CARD.md generator."""
from __future__ import annotations

from .constants import CLASSES, CONDITION_MULTIHOT, POOL_BRANCH, POOL_CONDITION, WEATHER_LABELS, WEATHER_PROTOCOL
from .manifests import MANIFEST_DESCRIPTIONS


def render_card(cfg: dict, release: dict, manifest_counts: dict[str, int], imbalance: dict) -> str:
    fog = cfg["fog"]
    recipes = "\n".join(f"| {r['name']} | {r['visibility_m'][0]}–{r['visibility_m'][1]} m |" for r in fog["recipes"])
    protocol = "\n".join(f"| `{k}` | {v} | {CONDITION_MULTIHOT[v] if v in CONDITION_MULTIHOT else '-'} |"
                         for k, v in WEATHER_PROTOCOL.items())
    manifests = "\n".join(
        f"| `{k}.jsonl` | {manifest_counts.get(k, 0)} | {MANIFEST_DESCRIPTIONS.get(k, '')} |" for k in sorted(manifest_counts))
    pools = "\n".join(f"| `{p}` | {POOL_CONDITION[p]} | {POOL_BRANCH[p]} |" for p in POOL_CONDITION)
    raw = release["input_artifacts"][0]
    sp = release["source_partition"]
    quota = release.get("teacher_quota", {})
    audits = release.get("audit", {}).get("audits", {})
    audit_rows = "\n".join(f"| {k} | {v.get('ok')} |" for k, v in audits.items())
    return f"""# {release['release_name']} — weather-aware four-teacher KD data release

* Artifact version: `{release['artifact_version']}`  ·  protocol `{release.get('protocol')}`  ·  class map `{release['class_map_version']}`  ·  manifest schema `{release['manifest_schema_version']}`
* Built from `{raw['repo_id']}` @ `{raw['revision']}` by weather-kd-data commit `{release['source_git_commit']}`
* Protocol commit (weather-kd-experiments): `{release.get('protocol_commit')}`
* Seed `{release['seed']}`, config sha256 `{release['config_sha256'][:16]}…`
{"* **FIXTURE RELEASE** — synthetic toy data for smoke tests only, not for results." if release.get('is_fixture') else ""}

## Licence and access

BDD100K and ACDC do **not** permit redistribution. This release must stay in a **private / gated** Hugging Face
repository. Cite the original datasets.

## Annotation source

BDD metadata **and** detection boxes are parsed directly from `bdd100k_labels_images_train.json` and
`bdd100k_labels_images_val.json` (`name`, `attributes.{{weather,scene,timeofday}}`, `labels[].category`,
`labels[].box2d`). No separate detection archive is required. Labels without `box2d`, with invalid
coordinates, too small after clipping or outside the class map are dropped and counted
(`reports/data_v4_report.json`, `invalid_annotation_summary`). Records with a missing or unknown weather tag
are excluded and counted.

`acdc_fog_test`: {release.get('acdc_fog_test')}. ACDC is an optional, evaluation-only input; it is never used
for training, validation or selection.

## Classes (`{release['class_map_version']}`)

{', '.join(f'{i} {c}' for i, c in enumerate(CLASSES))}

Labels are also written as YOLO txt files (`labels/` mirrors `images/`).

## Weather protocol

Every row keeps the raw tag (`weather_original`) and the protocol condition (`weather_protocol`).
Multi-hot order `{WEATHER_LABELS}`.

| raw tag | protocol | multi-hot |
|---|---|---|
{protocol}

Synthetic mixed conditions: `rain+fog` → `{CONDITION_MULTIHOT['rain+fog']}`, `snow+fog` → `{CONDITION_MULTIHOT['snow+fog']}`.
Real foggy images are {imbalance['foggy_share_train']:.3%} of BDD train ({imbalance['foggy_train_images']} images).

## Splits and strict role partition

* BDD official train → `train` / `val` by salted hash of the source video ({cfg['splits']['val_fraction']:.0%} val);
  BDD official val → locked `test`. `splits/split_assignment.csv` sha256 `{release['split_assignment_sha256']}`.
* Every train/val source gets exactly one role pool (salt `{sp['salt']}`; rules in `release.json`), frozen before
  synthesis. A source and every descendant stay in one pool, one branch and one split
  (`splits/source_partition.csv`, sha256 `{release['source_partition_sha256']}`).

| pool | condition | branch |
|---|---|---|
{pools}

## Teachers (four, single condition each)

| teacher | manifests | sources |
|---|---|---|
| T_benign | `teacher_benign_*` | `benign_teacher_source` (stratified clear / partly cloudy / overcast) |
| T_rain | `teacher_rain_*` | `rain_teacher_source` |
| T_fog | `teacher_fog_*` | `raw_fog_teacher_source` + depth fog of `clear_fog_teacher_source` |
| T_snow | `teacher_snow_*` | `snow_teacher_source` |

Equal quota of unique sources per teacher (`N = min(available)`), see `reports/teacher_quota.json`: {quota}.
Teachers never see mixed weather.

## Student and WeatherNet

`student_*` = benign / rain / raw-fog / snow student originals + depth fog of `clear_fog_student_source` + rain+fog
and snow+fog of the student rain / snow sources. `weather_multilabel_*` is the same distribution (WeatherNet).
`student_train_nomix` drops the mixed assets (experiment E0).

## Offline synthesis (`{fog['recipe_version']}`)

Depth: `{release['depth']['model_id']}` (revision `{release['depth']['model_revision']}`), metric metres, 16-bit PNG
in `depth_metric_16bit/` (`value × {cfg['depth'].get('png_scale_m_per_unit', 0.005)} = metres`).
`t(x) = exp(-β d(x))`, `I(x) = J(x) t(x) + A (1 - t(x))`, `β = -ln({fog.get('contrast_threshold', 0.02)}) / V`, A by
`{fog.get('atmospheric_light', {}).get('method')}`. One fixed recipe per source, assigned deterministically.

| recipe | visibility V |
|---|---|
{recipes}

Every synthetic asset records `asset_id`, `parent_source_id`, `split`, `role_branch`, `weather_original`,
`weather_multihot`, `synthetic_method`, `depth_model_name`, `depth_model_revision`, `beta`,
`atmospheric_light_method` and `seed` (manifests and `metadata/provenance.jsonl`).

Fog ablation: `student_train_fog_{{none,random,depth}}` share parent ids and counts; counts
{release.get('fog_ablation_counts')}.

## Audits

| audit | ok |
|---|---|
{audit_rows}

## Manifests

| file | rows | content |
|---|---:|---|
{manifests}

Real-weather tests (`bdd_test`, `bdd_real_fog_test`, `acdc_fog_test`) and synthetic mixed-weather tests
(`synthetic_rain_fog_test`, `synthetic_snow_fog_test`) must be reported separately; `undefined_weather_ood_test`
is an OOD table of its own.
"""


def render_repo_readme(release: dict) -> str:
    raw = release["input_artifacts"][0]
    return f"""---
license: other
pretty_name: weather-kd processed releases (private)
viewer: false
---

# weather-kd processed data

Derived, versioned releases built by `weather-kd-data` from `{raw['repo_id']}` @ `{raw['revision']}`.
Each release lives in `releases/<name>/` and is self-contained (images, depth, manifests, annotations,
checksums, `release.json`). Pin downstream configs to the **commit SHA** of this repository.

Latest release in this folder: `{release['release_name']}` (protocol `{release.get('protocol')}`).
See `DATASET_CARD.md`.

**Keep this repository private/gated:** BDD100K and ACDC do not permit redistribution.
"""
