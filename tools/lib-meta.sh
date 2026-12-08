# SPDX-License-Identifier: GPL-2.0-only
# lib-meta.sh: JSON helpers for the runners (bash 3.2 compatible, no python).
jstr() {
  # The final dot distinguishes a trailing newline from the end of input.
  printf '%s.' "$1" | LC_ALL=C awk '
    function escaped(text, i, c) {
      for (i = 1; i <= length(text); i++) {
        c = substr(text, i, 1)
        if (c == "\\" || c == "\"") printf "\\%s", c
        else printf "%s", (c in control ? control[c] : c)
      }
    }
    BEGIN {
      for (i = 1; i < 32; i++) control[sprintf("%c", i)] = sprintf("\\u%04x", i)
      printf "\""
    }
    NR > 1 { escaped(previous); printf "\\n" }
    { previous = $0 }
    END { escaped(substr(previous, 1, length(previous) - 1)); printf "\"" }
  '
}
jstr_or_null() { if [ -n "$1" ]; then jstr "$1"; else printf null; fi; }
# jobj k1 v1 k2 v2 ...: values are raw JSON
jobj() {
  local first=1; printf '{'
  while [ $# -ge 2 ]; do
    [ $first = 1 ] || printf ','; first=0
    printf '"%s":%s' "$1" "$2"; shift 2
  done
  printf '}'
}
env_json() { # driver-relevant environment
  local first=1 k
  printf '{'
  for k in $(env | grep -E '^(VK_DRIVER_FILES|VK_ICD_FILENAMES|MESA_[A-Z0-9_]*|AURORA_[A-Z0-9_]*|BOREALIS_[A-Z0-9_]*|HK_[A-Z0-9_]*|AGX_[A-Z0-9_]*|ASAHI_[A-Z0-9_]*|GB_[A-Z0-9_]*|MTL_[A-Z0-9_]*|DXVK_[A-Z0-9_]*|VKD3D_[A-Z0-9_]*)=' | cut -d= -f1 | sort -u); do
    [ $first = 1 ] || printf ','; first=0
    printf '"%s":%s' "$k" "$(jstr "$(printenv "$k")")"
  done
  printf '}'
}
pick_record_dir() { # pick_record_dir base -> base, base-b, base-c, ...
  local d=$1 s
  if [ ! -e "$d" ]; then echo "$d"; return; fi
  for s in b c d e f g h i j k l m n o p q r s t u v w x y z; do
    [ -e "$d-$s" ] || { echo "$d-$s"; return; }
  done
  echo "$d-$(date +%H%M%S)"
}
