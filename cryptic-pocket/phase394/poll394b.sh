#!/bin/sh
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
for i in $(seq 1 300); do
  s=$($P -I $C/phase394/push394b.py status 2>&1 | grep -o '"status": "[a-zA-Z]*"' | head -1)
  echo "[$i] 394b $s"
  case "$s" in *complete*|*error*|*cancel*) echo "FINISHED 394b: $s"; exit 0;; esac
  sleep 45
done
