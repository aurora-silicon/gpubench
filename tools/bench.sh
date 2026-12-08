#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# bench.sh: build, then record every API this machine can run, with output checks on.
#
#   tools/bench.sh [--apis LIST] [--device NAME] [--note TEXT] [--no-build]
#                  [--out-root DIR] [-- extra run-linux.sh/run-macos.sh arguments]
#
# Linux: --apis defaults to every executor in build/bin, from vk, gl (native),
# zink (GL through Zink) and d3d11/d3d12 (DXVK and vkd3d-proton; put their
# libraries on LD_LIBRARY_PATH first). macOS: always the Metal executors.
# Each API writes one record under records/<device>/; the record paths are
# listed at the end and in records/last-bench.txt (relative to records/).
# Copy records/ to the dashboard checkout and run dashboard/publish.sh
# records/last-bench.txt on the gpu-dashboard branch to put them on the site.
# The build is incremental: an existing build/ is reused as configured.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
APIS=""; BUILD=1; PASS=(); OUTROOT="$ROOT/records"
while [ $# -gt 0 ]; do
  case "$1" in
    --apis) APIS=$(echo "$2" | tr ',' ' '); shift 2;;
    --device|--note) PASS+=("$1" "$2"); shift 2;;
    --out-root) OUTROOT=$2; PASS+=("$1" "$2"); shift 2;;
    --no-build) BUILD=0; shift;;
    --) shift; PASS+=("$@"); break;;
    -h|--help) sed -n '3,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "bench.sh: unknown argument $1 (see --help)" >&2; exit 2;;
  esac
done
export GB_VERIFY=1
LIST="$OUTROOT/last-bench.txt"
mkdir -p "$OUTROOT"; : > "$LIST"
FAILED=""

record() { # label, command...: run one runner and keep the record path it prints
  local label=$1; shift
  echo "=== $label"
  local log; log=$(mktemp)
  "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  local rec; rec=$(sed -n 's/^record: //p' "$log" | tail -1)
  rm -f "$log"
  if [ -n "$rec" ]; then echo "$label ${rec#$OUTROOT/}" >> "$LIST"; fi
  [ "$rc" = 0 ] || FAILED="$FAILED $label"
}

if [ "$(uname -s)" = Darwin ]; then
  [ "$BUILD" = 1 ] && { "$HERE/build-macos.sh" || exit 1; }
  record metal "$HERE/run-macos.sh" ${PASS[@]+"${PASS[@]}"}
else
  BIN="$ROOT/build/bin"
  if [ "$BUILD" = 1 ]; then
    if [ ! -f "$ROOT/build/CMakeCache.txt" ]; then
      gen=""; command -v ninja >/dev/null && gen="-G Ninja"
      # shellcheck disable=SC2086
      cmake -S "$ROOT" -B "$ROOT/build" $gen -DCMAKE_BUILD_TYPE=Release -DGB_BUILD_GL=ON || exit 1
    fi
    cmake --build "$ROOT/build" -j "$(nproc)" || exit 1
  fi
  if [ -z "$APIS" ]; then
    [ -x "$BIN/gpubench-vk" ] && APIS="vk"
    [ -x "$BIN/gpubench-gl" ] && APIS="$APIS gl zink"
    [ -x "$BIN/gpubench-d3d11" ] && APIS="$APIS d3d11"
    [ -x "$BIN/gpubench-d3d12" ] && APIS="$APIS d3d12"
  fi
  [ -n "$APIS" ] || { echo "bench.sh: no executors in $BIN" >&2; exit 2; }
  for api in $APIS; do
    case "$api" in
      vk|d3d11|d3d12) record "$api" "$HERE/run-linux.sh" --api "$api" ${PASS[@]+"${PASS[@]}"};;
      gl) record gl-native env MESA_LOADER_DRIVER_OVERRIDE="${GB_GL_DRIVER:-aurora}" \
            "$HERE/run-linux.sh" --api gl ${PASS[@]+"${PASS[@]}"};;
      zink) record gl-zink env MESA_LOADER_DRIVER_OVERRIDE=zink \
            "$HERE/run-linux.sh" --api gl ${PASS[@]+"${PASS[@]}"};;
      *) echo "bench.sh: unknown api $api (vk, gl, zink, d3d11, d3d12)" >&2; exit 2;;
    esac
  done
fi

echo; echo "records (also in $LIST):"; cat "$LIST"
[ -z "$FAILED" ] || { echo "runner failed for:$FAILED" >&2; exit 1; }
