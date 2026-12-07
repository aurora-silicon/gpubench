#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# run-suite.sh: run plan lines and append result lines to a record directory.
# Portable (bash 3.2 on stock macOS, no python).
#
#   run-suite.sh --api vk|mtl|gl --bin DIR --out RECORD_DIR [--chunks a,b] [--plans "p1 p2"]
#                [--tests t1,t2] [--dry-run]
#
# Each plan line is "<chunk> <lane> <test> <args...>". lane "suite", or a lane
# named after the api (gl), runs gpubench-<api>; any other lane X runs
# gpubench-X-<api>. Results go to
# RECORD_DIR/results.jsonl, executor stderr to RECORD_DIR/log.txt, and one
# progress line per plan line to stdout. Each plan line is killed after
# GB_LINE_TIMEOUT seconds (default 300). A crash or a nonzero exit before
# producing a result is recorded as a failure.
# Standard Vulkan, GL and Metal executions default to --verify. GB_VERIFY=0 opts out.
set -u
LIMIT=${GB_LINE_TIMEOUT:-300}
API=""; BIN=""; OUT=""; CHUNKS=""; PLANS=""; TESTS=""; DRY=""
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
. "$HERE/lib-meta.sh"
while [ $# -gt 0 ]; do
  case "$1" in
    --api) API=$2; shift 2;;
    --bin) BIN=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --chunks) CHUNKS=$2; shift 2;;
    --plans) PLANS=$2; shift 2;;
    --tests) TESTS=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "run-suite.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$API" ] && [ -n "$BIN" ] && [ -n "$OUT" ] || { echo "usage: run-suite.sh --api vk|mtl|gl --bin DIR --out DIR" >&2; exit 2; }
if [ -z "$PLANS" ]; then
  PLANS="$ROOT/suite/plan.txt"
  [ -f "$ROOT/rt/plan.txt" ] && PLANS="$PLANS $ROOT/rt/plan.txt"
fi
mkdir -p "$OUT"
in_list() { # in_list item "a,b,c" (empty list = everything)
  [ -z "$2" ] && return 0
  case ",$2," in *",$1,"*) return 0;; esac
  return 1
}
completed_depths() {
  # Ignore nested fields, strings and the final unterminated line, if any.
  LC_ALL=C awk -v complete="$1" '
    NR > complete { exit }
    {
      rest = $0
      level = 0
      while (match(rest, /"([^"\\]|\\.)*"|[{}]|\[|\]/)) {
        token = substr(rest, RSTART, RLENGTH)
        rest = substr(rest, RSTART + RLENGTH)
        if (token == "{" || token == "[") level++
        else if (token == "}" || token == "]") level--
        else if (level == 1 && token == "\"depth\"" &&
                 match(rest, /^[[:space:]]*:[[:space:]]*[0-9]+[[:space:]]*[,}]/)) {
          depth = substr(rest, 1, RLENGTH)
          gsub(/[^0-9]/, "", depth)
          printf "%s,", depth
          break
        }
      }
    }
  ' "$result_file"
}
record_failure() { # exit status, whether an invocation-level failure is needed, executor options
  local rc=$1 unresolved=$2 depths="" mode=queue params="" depth pending="" invocation
  local output_lane=$lane sync_kind=host seen_work=0 completed default_depths=""
  local param_keys=$'\n' key count=0
  shift 2
  invocation=$(jobj chunk "$(jstr "$chunk")" options "$(jstr "$*")")
  if [[ ($API == d3d11 || $API == d3d12) && ($lane == suite || $lane == "$API") ]]; then
    output_lane=suite
    while [ "$#" -gt 1 ]; do
      case "$1" in
        --depths) depths=$2; shift ;;
        --mode) mode=$2; shift ;;
        --lane) output_lane=$2; shift ;;
        --param)
          if [[ $2 == *=* ]]; then
            key=$(jstr "${2%%=*}")
            # gb_param uses the first value when a key is repeated.
            if [[ $param_keys != *$'\n'"$key"$'\n'* ]]; then
              param_keys="$param_keys$key"$'\n'
              case $2 in
                kind=*) sync_kind=${2#*=} ;;
                work=*) seen_work=1 ;;
              esac
              params="${params:+$params,}$key:$(jstr "${2#*=}")"
            fi
          fi
          shift ;;
      esac
      shift
    done
    case $test in
      compile.pso) mode=queue; depths=1 ;;
      sync.signal)
        case "$API/$sync_kind" in
          */host|d3d11/query) mode=queue; depths=1 ;;
          d3d12/queue) mode=queues; depths=2 ;;
          *) depths="" ;;
        esac
        if [[ -n $depths && $seen_work == 0 ]]; then
          params="${params:+$params,}\"work\":\"compute.light\""
        fi ;;
      # Defaults shared by suite/d3d11 and suite/d3d12.
      compute.light|compute.heavy|render.light|render.heavy) default_depths=1,2,4,8,16,32,64 ;;
      compute.conv2d|render.draws|transfer.ops) default_depths=1,4 ;;
      render.deferred|render.shadow|render.postfx) default_depths=1,2 ;;
      *) depths="" ;;
    esac
    if [[ -n $default_depths ]]; then
      case $mode in
        queue|queues|procs) depths=${depths:-$default_depths} ;;
        *) depths="" ;;
      esac
    fi
    if [[ -n $depths ]]; then
      completed=$(completed_depths "$emitted") || return
      completed=",$completed"
      # Match the executor's GB_MAX_DEPTHS and discard any unparsed suffix.
      while [[ -n $depths && $count -lt 16 ]]; do
        depth=${depths%%,*}
        if [[ ! $depth =~ ^[+]?0*([1-9][0-9]*)$ ]]; then
          pending=""
          break
        fi
        depth=${BASH_REMATCH[1]}
        if [[ ${#depth} -gt 10 ]] || (( depth > 2147483647 )); then
          pending=""
          break
        fi
        if in_list "$depth" "$completed"; then
          # Repeated depths execute separately. Consume only one result.
          completed=${completed/,$depth,/,}
        else
          pending="${pending:+$pending }$depth"
        fi
        count=$((count + 1))
        [[ $depths == *,* ]] || break
        depths=${depths#*,}
      done
    fi
  fi
  # For executors that normalize the configuration, keep the invocation
  # evidence and leave the exact failed depth unknown.
  if [ -z "$pending" ]; then
    [ "$unresolved" = 1 ] || return 0
    pending=0; mode=queue; params=""
  fi
  for depth in $pending; do
    jobj schema '"gpubench-result/1"' lane "$(jstr "$output_lane")" test "$(jstr "$test")" \
      params "{$params}" mode "$(jstr "$mode")" depth "$depth" status '"fail"' \
      error "$(jstr "executor exited with code $rc; see log.txt")" invocation "$invocation" || return
    printf '\n' || return
  done
}
n=0
result_file=
trap 'if [ -n "$result_file" ]; then rm -f -- "$result_file"; fi' EXIT
# Split the list literally before the loop restores globbing for executor arguments.
set -f
for plan in $PLANS; do
  set +f
  [ -f "$plan" ] || continue
  while read -r chunk lane test args; do
    case "$chunk" in ''|'#'*) continue;; esac
    in_list "$chunk" "$CHUNKS" || continue
    in_list "$test" "$TESTS" || continue
    if [ "$lane" = suite ] || [ "$lane" = "$API" ]; then exe="$BIN/gpubench-$API"; else exe="$BIN/gpubench-$lane-$API"; fi
    n=$((n + 1))
    if [ ! -x "$exe" ]; then
      echo "$(date +%T) [$chunk] $lane $test $args: no executor $exe, skipped"
      continue
    fi
    # Run-control overrides (smoke passes) go to every executor as the
    # standard options of suite/README.md.
    ctl=""
    [ -n "${GB_WARMUP_MS:-}" ] && ctl="$ctl --warmup-ms $GB_WARMUP_MS"
    [ -n "${GB_RUNS:-}" ] && ctl="$ctl --runs $GB_RUNS"
    [ -n "${GB_RUN_MS:-}" ] && ctl="$ctl --run-ms $GB_RUN_MS"
    if { [ "$lane" = suite ] || [ "$lane" = "$API" ]; } && [ "${GB_VERIFY:-1}" = 1 ]; then
      case "$API" in gl|vk|mtl) ctl="$ctl --verify";; esac
    fi
    if [ -n "$DRY" ]; then echo "$exe --test $test${args:+ $args}$ctl"; continue; fi
    if [ -z "$result_file" ]; then
      result_file=$(mktemp "$OUT/.executor.XXXXXX") || exit 1
    fi
    t0=$(date +%s)
    echo "### $(date +%T) $lane $test${args:+ $args}$ctl" >> "$OUT/log.txt"
    # shellcheck disable=SC2086
    "$exe" --test "$test" $args $ctl > "$result_file" 2>> "$OUT/log.txt" < /dev/null &
    pid=$!
    # Get the timer PID before cancelling, even on an immediate executor exit.
    IFS= read -r timer < <(
      sleep "$LIMIT" </dev/null >/dev/null &
      timer=$!
      printf '%s\n' "$timer"
      wait "$timer"
      if [ "$?" -ne 143 ]; then
        # The runner cancels a pending timer with SIGTERM (143).
        kill -9 "$pid" 2>/dev/null
      fi
    ) || exit 1
    wait "$pid"; rc=$?
    kill "$timer" 2>/dev/null
    if [ "$rc" -eq 0 ]; then
      cat "$result_file" >> "$OUT/results.jsonl" || exit 1
    else
      # A killed executor may leave a partial JSON line. Keep the complete
      # lines and let the failed read set line to any incomplete tail.
      emitted=0
      line=
      while IFS= read -r line; do
        printf '%s\n' "$line" || exit 1
        emitted=$((emitted + 1))
      done < "$result_file" >> "$OUT/results.jsonl" || exit 1
      unresolved=0
      if [ "$rc" -ge 128 ] || [ "$emitted" -eq 0 ] || [ -n "$line" ]; then unresolved=1; fi
      record_failure "$rc" "$unresolved" $args $ctl >> "$OUT/results.jsonl" || exit 1
    fi
    echo "$(date +%T) [$chunk] $lane $test $args: rc=$rc $(( $(date +%s) - t0 ))s"
  done < "$plan"
done
[ "$n" -gt 0 ] || echo "run-suite.sh: no plan lines selected" >&2
exit 0
