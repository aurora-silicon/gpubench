#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# run-linux.sh: run the plan on this Linux machine and write one record.
#
#   run-linux.sh [--device NAME] [--api vk|gl|d3d11|d3d12] [--chunks a,b] [--tests t1,t2]
#                [--out-root DIR] [--bin DIR] [--lock FILE] [--note TEXT] [--plans "P1 P2"]
#
# --api picks the executor: gpubench-vk (default), gpubench-gl, gpubench-d3d11 or
# gpubench-d3d12. For gl, set MESA_LOADER_DRIVER_OVERRIDE to pick the Mesa GL
# driver; it is kept in the record. For d3d11 and d3d12, put the DXVK or
# vkd3d-proton libraries on LD_LIBRARY_PATH.
#
# --lock wraps every chunk in `flock FILE` (for example /var/tmp/gpu.lock), so
# the lock is held for one chunk at a time. After every chunk the GPU kernel
# log and the desktop are checked; a GPU fault stops the run.
# The record goes to <out-root>/<device>/linux/<date>-<kernel>-<mesa>/.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
. "$HERE/lib-meta.sh"
DEVICE=$(uname -n 2>/dev/null || echo linux); CHUNKS=""; TESTS=""; OUTROOT="$ROOT/records"
API=vk; BIN="$ROOT/build/bin"; LOCK=""; NOTE=""; PLANS_ARG=""; PLANS_SET=0
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE=$2; shift 2;;
    --api) API=$2; shift 2;;
    --chunks) CHUNKS=$2; shift 2;;
    --tests) TESTS=$2; shift 2;;
    --out-root) OUTROOT=$2; shift 2;;
    --bin) BIN=$2; shift 2;;
    --lock) LOCK=$2; shift 2;;
    --note) NOTE=$2; shift 2;;
    --plans) PLANS_SET=1; PLANS_ARG=$2; shift 2;;
    *) echo "run-linux.sh: unknown argument $1" >&2; exit 2;;
  esac
done
# --plans picks the plan files (relative paths are taken from the repository root);
# the default is the standard plan plus the RT plan, or the plans of the --api.
if [ "$PLANS_SET" = 1 ]; then
  PLANS=""
  set -f
  for p in $PLANS_ARG; do
    case "$p" in /*) ;; *) p="$ROOT/$p";; esac
    [ -f "$p" ] || { echo "no plan $p" >&2; exit 2; }
    PLANS="${PLANS:+$PLANS }$p"
  done
  set +f
  [ -n "$PLANS" ] || { echo "run-linux.sh: --plans requires at least one plan" >&2; exit 2; }
elif [ "$API" = gl ]; then
  PLANS="$ROOT/suite/plan-gl-90pct.txt $ROOT/suite/plan-gl-90pct-w2.txt"
elif [ "$API" = d3d11 ]; then
  PLANS="$ROOT/suite/plan-d3d.txt"
elif [ "$API" = d3d12 ]; then
  PLANS="$ROOT/suite/plan-d3d.txt $ROOT/suite/plan-d3d12.txt"
else
  PLANS="$ROOT/suite/plan.txt"; [ -f "$ROOT/rt/plan.txt" ] && PLANS="$PLANS $ROOT/rt/plan.txt"
fi
case "$API" in vk|gl|d3d11|d3d12) ;; *) echo "run-linux.sh: --api must be vk, gl, d3d11 or d3d12" >&2; exit 2;; esac
EXE="$BIN/gpubench-$API"
[ -x "$EXE" ] || { echo "no $EXE (build first)" >&2; exit 2; }
INFO=$("$EXE" --info 2>/dev/null) || { echo "gpubench-$API --info failed" >&2; exit 3; }
KREL=$(uname -r)
MESA=$(printf '%s' "$INFO" | grep -o 'git-[0-9a-f]*' | head -1 | cut -c5-11)
[ -n "$MESA" ] || MESA=$(printf '%s' "$INFO" | grep -o 'Mesa [0-9][^ ,)"]*' | head -1 | cut -d' ' -f2)
# D3D runs on a Vulkan driver. gpubench-d3d12 names the driver it used; for
# gpubench-d3d11, take the Mesa revision from gpubench-vk only when that probe
# reports the adapter's vendor and device IDs, so it describes the same GPU.
info_id() { printf '%s' "$1" | sed -n "s/.*\"$2\":\"\{0,1\}\([0-9a-fA-Fx]*\).*/\1/p"; }
same_gpu() {
  local v1 d1 v2 d2
  v1=$(info_id "$1" vendor_id); d1=$(info_id "$1" device_id)
  v2=$(info_id "$2" vendor_id); d2=$(info_id "$2" device_id)
  [ -n "$v1$d1" ] && [ -n "$v2$d2" ] && [ $((v1)) -ne 0 ] && [ $((v1)) -eq $((v2)) ] && [ $((d1)) -eq $((d2)) ]
}
case "$API" in d3d*) if [ -z "$MESA" ]; then
  VK_INFO=$("$BIN/gpubench-vk" --info 2>/dev/null) || VK_INFO=""
  same_gpu "$INFO" "$VK_INFO" && MESA=$(printf '%s' "$VK_INFO" | grep -o 'git-[0-9a-f]*' | head -1 | cut -c5-11)
fi;; esac
DATE=$(date -u +%Y%m%d)
REC=$(pick_record_dir "$OUTROOT/$DEVICE/linux/$DATE-$KREL-${MESA:-unknown}")
mkdir -p "$REC"
T0=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)

state_json() {
  local first=1 z t v p
  printf '{"thermal":{'
  for z in /sys/class/thermal/thermal_zone*; do
    [ -r "$z/temp" ] || continue
    t=$(cat "$z/type" 2>/dev/null); v=$(cat "$z/temp" 2>/dev/null) || continue
    [ $first = 1 ] || printf ','; first=0
    printf '"%s":%s' "$(basename "$z"):$t" "${v:-null}"
  done
  printf '},"cpufreq_khz":{'; first=1
  for p in /sys/devices/system/cpu/cpufreq/policy*; do
    [ -r "$p/scaling_cur_freq" ] || continue
    [ $first = 1 ] || printf ','; first=0
    printf '"%s":%s' "$(basename "$p")" "$(cat "$p/scaling_cur_freq")"
  done
  printf '},"devfreq":{'; first=1
  for p in /sys/class/devfreq/*; do
    [ -r "$p/cur_freq" ] || continue
    [ $first = 1 ] || printf ','; first=0
    printf '"%s":%s' "$(basename "$p")" "$(jstr "$(cat "$p/cur_freq") $(cat "$p/governor" 2>/dev/null)")"
  done
  printf '},"loadavg":%s}' "$(jstr "$(cat /proc/loadavg)")"
}

module_json() { # the GPU kernel module: aurora, or asahi on kernels before the rename
  local m=/sys/module/aurora f bid="" first=1
  [ -d "$m" ] || m=/sys/module/asahi
  [ -d "$m" ] || { printf null; return; }
  f=$m/notes/.note.gnu.build-id
  bid=$( (cat "$f" 2>/dev/null || sudo -n cat "$f" 2>/dev/null) | od -An -tx1 -v | tr -d ' \n' | tail -c 40)
  printf '{"name":"%s","build_id":%s,"srcversion":%s,"params":{' "${m##*/}" "$(jstr_or_null "$bid")" \
    "$(jstr_or_null "$(cat $m/srcversion 2>/dev/null)")"
  for f in $m/parameters/*; do
    [ -r "$f" ] || continue
    [ $first = 1 ] || printf ','; first=0
    printf '"%s":%s' "$(basename "$f")" "$(jstr "$(cat "$f" 2>/dev/null)")"
  done
  printf '}}'
}

gpu_log() { # kernel log lines since the run started that point at GPU trouble
  journalctl -k --since "@$T0" --no-hostname --no-pager -q 2>/dev/null |
    grep -iE 'aurora|asahi|agx|drm' | grep -iE 'GPU fault|page fault|crashed|runtime stopped|client failed|timed out|timeout|still draining|queued-failure|hang|recover' || true
}

gpu_notes() { # other GPU driver lines worth keeping with the record (do not stop the run)
  journalctl -k --since "@$T0" --no-hostname --no-pager -q 2>/dev/null | grep -iE 'aurora|asahi|agx' |
    grep -viE 'GPU fault|page fault|crashed|runtime stopped|client failed|timed out|timeout|still draining|queued-failure|hang|recover' |
    sed -E 's/^.*(aurora|asahi|agx)/\1/I; s/[0-9]{4,}/N/g' | sort | uniq -c | sort -rn | head -20 || true
}

desktop_alive() {
  if pgrep -x Hyprland >/dev/null 2>&1; then echo true; elif [ -n "${WAYLAND_DISPLAY:-}" ]; then echo false; else echo null; fi
}

linux_firmware() { # OS/system firmware version from device tree, else GPU kernel log
  local prop dir path v
  for prop in aurora,os-fw-version aurora,system-fw-version asahi,os-fw-version asahi,system-fw-version; do
    if [ -n "${_GB_DT_CHOSEN_DIR:-}" ]; then
      path="$_GB_DT_CHOSEN_DIR/$prop"
      if [ -r "$path" ]; then
        v=$(LC_ALL=C tr -d '\0\r\n' < "$path" 2>/dev/null | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | cut -c1-40)
        if [ -n "$v" ]; then printf '%s' "$v"; return; fi
      fi
    else
      for dir in /proc/device-tree/chosen /sys/firmware/devicetree/base/chosen; do
        path="$dir/$prop"
        [ -r "$path" ] || continue
        v=$(LC_ALL=C tr -d '\0\r\n' < "$path" 2>/dev/null | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | cut -c1-40)
        if [ -n "$v" ]; then printf '%s' "$v"; return; fi
      done
    fi
  done
  journalctl -k -b --no-hostname --no-pager -q 2>/dev/null |
    grep -iE '(aurora|asahi|agx).*(firmware|fw).*version' | tail -1 |
    LC_ALL=C awk '{
      low = tolower($0)
      if (match(low, /.*(firmware|fw)[^0-9]*/)) {
        out = substr($0, RSTART + RLENGTH)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", out)
        if (out != "") print substr(out, 1, 40)
      }
    }'
}

STATE_BEFORE=$(state_json)
echo "record: $REC"
# chunk order follows the plans
ALL=$(set -f; cat $PLANS | awk '$1 !~ /^#/ && NF >= 3 {print $1}' | awk '!seen[$0]++')
if [ -n "$CHUNKS" ]; then SEL=$(echo "$CHUNKS" | tr ',' ' '); else SEL=$ALL; fi
STOPPED=""
DESK0=$(desktop_alive)
OK_PREV=-1
for c in $SEL; do
  # Optional cool-down before each chunk. A chunk that recorded no ok rows
  # added no heat, so the chunk after it starts without one.
  OK=$(grep -c '"status":"ok"' "$REC/results.jsonl" 2>/dev/null || true)
  if [ -n "${GB_COOLDOWN_CMD:-}" ] && [ "$OK" != "$OK_PREV" ]; then
    sh "$GB_COOLDOWN_CMD" "$REC" "$c"
  fi
  OK_PREV=$OK
  echo "$(date +%T) chunk $c"
  if [ -n "$LOCK" ]; then
    flock "$LOCK" "$HERE/run-suite.sh" --api "$API" --bin "$BIN" --out "$REC" --chunks "$c" ${TESTS:+--tests "$TESTS"} --plans "$PLANS"
  else
    "$HERE/run-suite.sh" --api "$API" --bin "$BIN" --out "$REC" --chunks "$c" ${TESTS:+--tests "$TESTS"} --plans "$PLANS"
  fi
  bad=$(gpu_log)
  desk=$(desktop_alive)
  if [ -n "$bad" ] || { [ "$DESK0" = true ] && [ "$desk" != true ]; }; then
    echo "STOP after chunk $c: desktop=$desk"; printf '%s\n' "$bad" | tail -20
    STOPPED="after chunk $c"
    break
  fi
done
STATE_AFTER=$(state_json)
FW=$(linux_firmware)
OSV=$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-linux}")
GPU_NAME=$(printf '%s' "$INFO" | sed -n 's/.*"device_name":"\([^"]*\)".*/\1/p')
[ -n "$GPU_NAME" ] || GPU_NAME=$(printf '%s' "$INFO" | sed -n 's/.*"\(renderer\|adapter\)":"\([^"]*\)".*/\2/p') # gl and d3d
SUITE_SHA=$(cat "$BIN/SUITE_SHA" 2>/dev/null || git -C "$ROOT" describe --always --dirty=+dirty --abbrev=7 2>/dev/null || echo unknown)
HEALTH=$(jobj gpu_log_lines "$(jstr "$(gpu_log)")" gpu_other_lines "$(jstr "$(gpu_notes)")" desktop_alive "$(desktop_alive)" stopped "$(jstr_or_null "$STOPPED")")
jobj schema '"gpubench-record/1"' device "$(jstr "$DEVICE")" os '"linux"' os_version "$(jstr "$OSV")" \
  os_build null kernel "$(jstr "$KREL")" kernel_module "$(module_json)" driver "$INFO" \
  mesa_sha "$(jstr_or_null "$MESA")" gpu "$(jobj name "$(jstr "$GPU_NAME")")" firmware "$(jstr_or_null "$FW")" \
  date_utc "$(jstr "$START_ISO")" host "$(jstr "$(uname -n)")" suite_sha "$(jstr "$SUITE_SHA")" \
  runner "$(jobj plans "$(jstr "$(set -f; for p in $PLANS; do printf '%s ' "${p#$ROOT/}"; done | sed 's/ $//')")" chunks "$(jstr "$(echo $SEL | tr ' ' ',')")" env "$(env_json)" duration_s "$(( $(date +%s) - T0 ))")" \
  state_before "$STATE_BEFORE" state_after "$STATE_AFTER" health "$HEALTH" notes "$(jstr "$NOTE")" > "$REC/meta.json"
echo "$(date +%T) done: $(wc -l < "$REC/results.jsonl" 2>/dev/null || echo 0) results in $REC ${STOPPED:+(STOPPED $STOPPED)}"
