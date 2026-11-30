#!/usr/bin/env bash
# M13b throughput/RAM measurement (MILESTONE_13 required test 4): the M10a measurement
# (m10a_q3v.sh) with the batched protocol. NMA + 216 waters, MACE-OFF23 small, cueq float32 CUDA.
#   spikes/m10/m13b_batch.sh P K C      C = beads_per_batch, or "ipi" for the unbatched protocol
# e.g. `32 1 16` (the measurement) and `32 4 ipi` (the same-session control).
# Needs target/release/pimd-rs (no torch feature needed), .venv-cueq/ (docs/USAGE.md), GNU time.
# Output: spikes/m10/out/m13b/P<P>_k<K>_c<C>/{<run>/, wall.txt, client*.log, gpu_*.log}.
set -euo pipefail
cd "$(dirname "$0")/../.."
p=$1; k=$2; c=$3
[ -x /usr/bin/time ] || { echo "needs GNU time at /usr/bin/time (apt install time)" >&2; exit 1; }
out=spikes/m10/out/m13b/P${p}_k${k}_c${c}
rm -rf "$out"; mkdir -p "$out"
{ date -Is; uptime; free -m | sed -n 2p; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; git rev-parse --short HEAD; } >> "$out/wall.txt"
if [ "$c" = ipi ]; then batch_flag=(); else batch_flag=(--batch); fi
for n in 40 200; do
  run=p${p}_n$n
  d=$out/$run; mkdir -p "$d"
  sock=$(mktemp -u /tmp/m13b-XXXXXX.sock)
  python3 - "$run" "$sock" "$k" "$c" "$d/config.toml" <<'EOF'
import re, sys
run, sock, k, c, dst = sys.argv[1:]
s = open(f"studies/m8-nma-water/configs/pilot/{run}.toml").read()
pot = f'[potential]\nkind = "socket"\naddress = "unix:{sock}"\nn_clients = {k}\ntimeout_s = 600.0\n'
if c != "ipi":
    pot += f'protocol = "batch"\nbeads_per_batch = {c}\n'
s = re.sub(r"\[potential\]\n.*?\n\n", pot + "\n", s, flags=re.S)
open(dst, "w").write(s)
EOF
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$out/gpu_$n.log" &
  smi=$!
  pids=()
  for j in $(seq 1 "$k"); do
    pixi run -e ml /usr/bin/time -f "maxrss_kb %M" .venv-cueq/bin/python \
      crates/pimd-torch/scripts/mace_client.py ff_models/mace_off23/MACE-OFF23_small.model \
      --config "$d/config.toml" --address "unix:$sock" "${batch_flag[@]}" \
      --backend cueq --dtype float32 --device cuda < /dev/null > "$out/client_${n}_$j.log" 2>&1 &
    pids+=($!)
  done
  s=$(date +%s.%N)
  RAYON_NUM_THREADS=4 target/release/pimd-rs "$d/config.toml" --out "$d" > "$d/stdout.log" 2>&1 || echo "$run engine failed" | tee -a "$out/wall.txt"
  e=$(date +%s.%N)
  for pid in "${pids[@]}"; do wait "$pid" || echo "client $pid exit $?" | tee -a "$out/wall.txt"; done
  kill "$smi"
  echo "$run wall_s $(echo "$e - $s" | bc)" | tee -a "$out/wall.txt"
  rss=$(grep -h maxrss_kb "$out"/client_"${n}"_*.log | awk '{t += $2; if ($2 > m) m = $2} END {printf "sum_MB %.0f max_MB %.0f", t/1024, m/1024}')
  gpu=$(sort -n "$out/gpu_$n.log" | tail -1)
  echo "$run clients_rss $rss gpu_peak_MiB $gpu" | tee -a "$out/wall.txt"
done
awk '/p[0-9]+_n40 wall_s/ {a=$3} /p[0-9]+_n200 wall_s/ {b=$3} END {printf "ms_per_step %.1f\n", (b-a)/160*1000}' "$out/wall.txt" | tee -a "$out/wall.txt"
