#!/usr/bin/env bash
# Offline smoke test of weather-kd-data on the tiny data-v4 fixture: no token, no real data, CPU is enough.
# Everything is written under $WKD_ROOT/smoke (safe to delete).
#
#   ./scripts/run_smoke.sh [--skip-tests]
WKD_MODULE=weather-kd-data
source "$(dirname "$0")/vast_common.sh"
SKIP_TESTS=0
[[ "${1:-}" == "--skip-tests" ]] && SKIP_TESTS=1
SMOKE="$WKD_ROOT/smoke"
mkdir -p "$SMOKE"
if [[ $SKIP_TESTS -eq 0 ]]; then
  log "unit + policy tests"
  (cd "$REPO_DIR" && PY -m pytest -q -p no:cacheprovider)
fi
log "fixture pipeline in $SMOKE"
cd "$SMOKE"
PY "$REPO_DIR/scripts/make_fixture.py" --out "$SMOKE/fixture/processed_mirror"
PY -m wkd_data.handoff --help >/dev/null
log "SMOKE OK ($SMOKE)"
