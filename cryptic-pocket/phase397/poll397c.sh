#!/bin/sh
cd /Users/shivenkhurana/bioproj/cryptic-pocket
PY=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
i=0
while [ $i -lt 120 ]; do
  s=$($PY -I phase397/push_397c.py status 2>&1 | grep -oE '"status": "[a-zA-Z]*"' | head -1)
  echo "[$i] 397c $s"
  case "$s" in
    *complete*|*error*|*cancel*) echo "FINISHED 397c: $s"; break ;;
  esac
  i=$((i+1)); sleep 60
done
$PY -I phase397/push_397c.py output 2>&1 | tail -4
mv -f phase397/out/log.txt phase397/out/log_397c.txt 2>/dev/null
echo POLL397CDONE
