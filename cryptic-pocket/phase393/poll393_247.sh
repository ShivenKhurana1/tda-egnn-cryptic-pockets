#!/bin/sh
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
for i in $(seq 1 400); do
  s=$($P -I $C/phase393/push393_247.py status 2>&1 | grep -o '"status": "[a-zA-Z]*"' | head -1)
  echo "[$i] 247 $s"
  case "$s" in
    *complete*|*error*|*cancel*) echo "FINISHED 247: $s"; exit 0;;
  esac
  sleep 45
done
