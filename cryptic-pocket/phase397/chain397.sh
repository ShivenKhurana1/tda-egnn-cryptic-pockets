#!/bin/sh
# Poll arm A and arm B's pretrain; push arm B's stack only when the pretrain's gates are in the log.
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
cd $C
wait_for() {   # $1 = push script tag
  for i in $(seq 1 200); do
    s=$($P -I phase397/push_$1.py status 2>&1 | grep -o '"status": "[a-zA-Z]*"' | head -1)
    echo "[$i] $1 $s"
    case "$s" in *complete*|*error*|*cancel*) echo "FINISHED $1: $s"; return 0;; esac
    sleep 45
  done
  return 1
}
wait_for 397a
$P -I phase397/push_397a.py output 2>&1 | tail -2
mv phase397/out/log.txt phase397/out/log_397a.txt 2>/dev/null
wait_for 397b_pre
$P -I phase397/push_397b_pre.py output 2>&1 | tail -2
mv phase397/out/log.txt phase397/out/log_397b_pre.txt 2>/dev/null
if grep -q "GATE 1 (pool side) PASSED" phase397/out/log_397b_pre.txt 2>/dev/null \
   && grep -q "GATE 3a PASSED" phase397/out/log_397b_pre.txt 2>/dev/null; then
  echo "arm B pretrain gates PASSED -- pushing arm B's stack"
  $P -I phase397/push_397b_stack.py push 2>&1 | grep -E 'versionNumber"|hasError'
  wait_for 397b_stack
  $P -I phase397/push_397b_stack.py output 2>&1 | tail -2
  mv phase397/out/log.txt phase397/out/log_397b_stack.txt 2>/dev/null
else
  echo "arm B pretrain gates NOT found -- 397b_stack NOT pushed"
fi
echo CHAIN397DONE
