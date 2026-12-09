#!/usr/bin/env bash
# Whole computation chain: C++/TBB computation, then the Python figure scripts.
#   cpp/run_all.sh            build + everything (several hours on 32 cores, mostly uncertainty/twin/struct)
#   cpp/run_all.sh code       one stage only: build | code | calibration | projection | figures
# Order matters: projection reads calibration/out_mangsang/calibration_base.json.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/cpp/bin"
PY="${PYTHON:-python3}"
stage="${1:-all}"
NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
t() { echo; echo "== $*  [$(date '+%F %T')]"; local s=$SECONDS; "$@"; echo "-- $(( SECONDS - s )) s: $1"; }

build() {
  local prefix=(); [ -d /opt/homebrew ] && prefix=(-DCMAKE_PREFIX_PATH=/opt/homebrew)
  cmake -S "$ROOT/cpp" -B "$ROOT/cpp/build" ${prefix[@]+"${prefix[@]}"} -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$ROOT/cpp/build" -j "$NPROC"
}

code() {
  cd "$ROOT/code"
  t "$BIN/code_run_ensemble"
  t "$BIN/code_run_shelter"
  t "$BIN/code_erosion_frames"
  t "$BIN/code_shelter_figdata"
  t "$BIN/code_shelter_theory"
  t "$BIN/code_diag_shelter_theory"
}

calibration() {
  cd "$ROOT/calibration"
  for tag in base sun free; do t "$BIN/calibration_calibrate" --site gungchon "$tag"; done
  t "$BIN/calibration_uncertainty" --site gungchon 80
  t "$BIN/calibration_twin" --site gungchon
  t "$BIN/calibration_figdata" --site gungchon
  for tag in base sun trend; do t "$BIN/calibration_calibrate" --site mangsang "$tag"; done
  t "$BIN/calibration_placebo" --site mangsang
  t "$BIN/calibration_uncertainty" --site mangsang 64
  t "$BIN/calibration_twin" --site mangsang
  t "$BIN/calibration_check_empirical" --site mangsang
  t "$BIN/calibration_figdata" --site mangsang
}

projection() {
  cd "$ROOT/projection"
  t "$BIN/projection_ensemble_mangsang" 500
  t "$BIN/projection_vuln"
  t "$BIN/projection_measures"
  t "$BIN/projection_struct_mangsang" run 500
  t "$BIN/projection_struct_mangsang" extra 500 calibrated
  t "$BIN/projection_struct_vuln"
  t "$BIN/projection_struct_mangsang" matched 500
  t "$BIN/projection_struct_vuln" matched
  t "$BIN/projection_reg_vuln"
  t "$BIN/projection_salient" model
  t "$BIN/projection_salient" compare
  t "$BIN/projection_figdata" all
}

figures() {
  cd "$ROOT/code"
  "$PY" make_erosion_images.py; "$PY" make_figures_shelter.py; "$PY" make_figures_shelter_theory.py
  cd "$ROOT/calibration"
  COAST_SITE=gungchon "$PY" make_figures.py; COAST_SITE=mangsang "$PY" make_figures_s2.py
  cd "$ROOT/projection"
  for f in make_figures_proj.py make_figures_struct.py make_figures_salient.py make_figures_reg.py; do "$PY" "$f"; done
}

case "$stage" in
  all) build; code; calibration; projection; figures ;;
  build|code|calibration|projection|figures) "$stage" ;;
  *) echo "unknown stage $stage" >&2; exit 1 ;;
esac
