#!/bin/sh
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
for i in $(seq 1 120); do
  s=$($P -I $C/phase386/push386.py status 2>&1 | grep -o '"status": "[a-zA-Z]*"' | head -1)
  echo "[$i] $s"
  case "$s" in
    *complete*|*error*|*cancel*) echo "FINISHED: $s"; $P -I $C/phase386/push386.py output 2>&1 | tail -40; exit 0;;
  esac
  sleep 30
done
echo "poll timed out"
