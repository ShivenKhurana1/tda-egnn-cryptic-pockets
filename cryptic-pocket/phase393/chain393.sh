#!/bin/sh
# Push 246, wait for it, then push 247 when a GPU slot frees. Each takes ~2 h (32 trainings + 16-seed scoring).
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
for p in 246 247; do
  for i in $(seq 1 240); do
    o=$($P -I $C/phase393/push393_$p.py push 2>&1)
    if echo "$o" | grep -q '"hasError": false'; then echo "=== $p pushed ==="; break; fi
    echo "[$i] $p push refused: $(echo "$o" | grep -o '"error": "[^"]*"' | head -1)"
    sleep 60
  done
  sh $C/phase393/poll393_$p.sh
  $P -I $C/phase393/push393_$p.py output 2>&1 | tail -4
  mv $C/phase393/out/log.txt $C/phase393/out/log_$p.txt 2>/dev/null
done
echo "ALL DONE"
