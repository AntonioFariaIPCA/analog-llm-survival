#!/usr/bin/env bash

IDLE_MIN=${IDLE_MIN:-5}
ROOM_MIN=${ROOM_MIN:-10}
ROOM_GIB=${ROOM_GIB:-30}
HERE="$(cd "$(dirname "$0")" && pwd)"
declare -A idle_since room_since told_idle told_room
me=$(id -u)

while true; do
  gpus=$(awk -F= '/^allowed_gpus/ {gsub(/ /,"",$2); gsub(/,/," ",$2); print $2}' \
         "$HERE/gpu_budget.conf")
  now=$(date +%s)
  for g in $gpus; do
    q=$(nvidia-smi -i "$g" --query-gpu=memory.total,memory.used \
        --format=csv,noheader,nounits 2>/dev/null) || continue
    total=${q%%,*}; used=${q##*, }
    pids=$(nvidia-smi -i "$g" --query-compute-apps=pid \
           --format=csv,noheader 2>/dev/null)
    n=0; foreign=0
    for p in $pids; do
      n=$((n + 1))
      [ "$(stat -c %u /proc/$p 2>/dev/null)" = "$me" ] || foreign=1
    done
    free_gib=$(( (total - used) / 1024 ))

    if [ "$n" -eq 0 ]; then
      : "${idle_since[$g]:=$now}"
      if [ -z "${told_idle[$g]}" ] && \
         [ $((now - idle_since[$g])) -ge $((IDLE_MIN * 60)) ]; then
        echo "$(date +%H:%M) IDLE gpu$g: no processes for $(( (now - idle_since[$g]) / 60 )) min (${free_gib} GiB free)"
        told_idle[$g]=1
      fi
    else
      unset "idle_since[$g]" "told_idle[$g]"
    fi

    if [ "$n" -gt 0 ] && [ "$foreign" -eq 0 ] && [ "$free_gib" -ge "$ROOM_GIB" ]; then
      : "${room_since[$g]:=$now}"
      if [ -z "${told_room[$g]}" ] && \
         [ $((now - room_since[$g])) -ge $((ROOM_MIN * 60)) ]; then
        echo "$(date +%H:%M) ROOM gpu$g: ${free_gib} GiB free for $(( (now - room_since[$g]) / 60 )) min beside $n process(es)"
        told_room[$g]=1
      fi
    else
      unset "room_since[$g]" "told_room[$g]"
    fi
  done
  sleep 60
done
