#!/bin/sh
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
for i in $(seq 1 300); do
  s=$($P -I $C/phase392/push392_247.py status 2>&1 | grep -o '"status": "[a-zA-Z]*"' | head -1)
  echo "[$i] 247 $s"
  case "$s" in
    *complete*|*error*|*cancel*) echo "FINISHED 247: $s"; $P -I $C/phase392/push392_247.py output 2>&1 | tail -30; exit 0;;
  esac
  sleep 40
done
echo "poll 247 timed out"
