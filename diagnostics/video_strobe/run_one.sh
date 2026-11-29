#!/bin/bash
# run_one.sh NAME  -- instrument + compare + analyze one video listed in videos.tsv (run from repo root)
# Outputs go to $OUT/runs/NAME (OUT defaults to this script's folder).
D=$(cd "$(dirname "$0")" && pwd)
O=${OUT:-$D}
IFS=$'\t' read -r name mp4 pol dens seed title < <(grep -P "^$1\t" "$D/videos.tsv")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/runs"
python3 "$D/instrument.py" "$name" "$pol" "$dens" "$seed" "$title" "$O/runs" > "$O/runs_$name.log" 2>&1
python3 "$D/compare.py" "results/videos/$mp4.mp4" "$O/runs/$name" > "$O/runs/$name/compare_out.txt" 2>&1
python3 "$D/analyze.py" "$O/runs/$name" > "$O/runs/$name/analyze_out.txt" 2>&1
echo "done $name"
