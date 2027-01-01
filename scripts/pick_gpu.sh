#!/bin/bash
# scripts/pick_gpu.sh : prints "INDEX GFX" of the AMD GPU with the most compute units, for example "0 gfx1032".
# A Ryzen processor often has a small GPU of its own with a higher version number than the graphics card.
NODES=${KFD_NODES:-/sys/class/kfd/kfd/topology/nodes}
index=0 best=0 answer=
for node in $(ls -v "$NODES" 2>/dev/null); do
  # the KFD topology stores gfx1201 as 120001: major, minor and stepping in two digits each
  read -r version units < <(awk '$1=="gfx_target_version"{v=$2} $1=="simd_count"{s=$2} END{print v+0, s+0}' "$NODES/$node/properties" 2>/dev/null)
  [ "${version:-0}" -gt 0 ] || continue   # the processor is a node too
  if [ "$units" -gt "$best" ]; then
    best=$units answer="$index $(printf 'gfx%d%x%x' $((version / 10000)) $((version / 100 % 100)) $((version % 100)))"
  fi
  index=$((index + 1))
done
[ -n "$answer" ] && echo "$answer"
