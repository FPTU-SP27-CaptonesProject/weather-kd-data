#!/usr/bin/env bash
# Real run of Module 1 (Member 1): raw BDD JSON + images -> processed data-v4 -> handoff-data-v4.yaml.
#
#   ./scripts/run_real.sh --input-lock configs/input.local.yaml [--profile rtx-4090] [--resume | --new-run] [--dry-run]
#
# Transaction: preflight -> build (depth + offline fog; resumable per source image) -> validate -> upload to the
# processed repo -> publish handoff.  Nothing is uploaded unless validate_release.py passed.  With --resume, steps
# already completed in the interrupted run are skipped and the build continues from its synthesis log.
WKD_MODULE=weather-kd-data
source "$(dirname "$0")/vast_common.sh"
parse_common "$@"
[[ ${#INPUT_LOCKS[@]} -ge 1 ]] || die "--input-lock configs/input.local.yaml is required (raw revision, depth revision, protocol commit)"
CONFIG="${WKD_CONFIG:-configs/data-v4.yaml}"
RELEASE="${WKD_RELEASE:-data-v4}"
OUT="$WKD_ROOT/out/$(lock_id)"
mapfile -t A < <(common_py_args)
A+=(--output-path "$OUT")

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module data --config "$CONFIG" "${A[@]}") || true
  (cd "$REPO_DIR" && PY scripts/build_release.py --config "$CONFIG" "${A[@]}" --dry-run)
  log "dry run only: nothing was written to the Hub"; exit 0
fi

txn_start "./scripts/run_real.sh $*"
step preflight PY -m wkd_data.preflight --module data --config "$CONFIG" "${A[@]}" --check-write "$(PY -c 'import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))["output"]["repo_id"])' "$REPO_DIR/$CONFIG")"
step build     PY scripts/build_release.py    --config "$CONFIG" "${A[@]}"
step validate  PY scripts/validate_release.py --config "$CONFIG" --release "$RELEASE" "${A[@]}"
step upload    PY scripts/upload_release.py   --config "$CONFIG" --release "$RELEASE" "${A[@]}"
step handoff   PY scripts/publish_handoff.py  --config "$CONFIG" --release "$RELEASE" "${A[@]}" --out "$OUT/handoff-data-v4.yaml"
copy_handoff "$OUT/handoff-data-v4.yaml"
txn_success
