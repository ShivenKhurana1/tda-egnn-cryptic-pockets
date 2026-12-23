#!/bin/sh
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
cd /Users/shivenkhurana/bioproj/cryptic-pocket
i=0
while [ $i -lt 240 ]; do
  s=$($P -I phase399/push399.py status 2>&1 | grep -oE '"status": "[a-zA-Z]*"' | head -1)
  echo "$(date +%H:%M:%S) $s"
  case "$s" in
    *complete*|*error*|*cancel*) break ;;
  esac
  i=$((i+1)); sleep 30
done
$P -I phase399/push399.py output 2>&1 | tail -6
echo POLL399DONE
