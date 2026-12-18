#!/bin/sh
# Wait for 394a, verify its gates in the log, then push 394b only if they passed.
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
sh $C/phase394/poll394a.sh
$P -I $C/phase394/push394a.py output >/dev/null 2>&1
mv $C/phase394/out/log.txt $C/phase394/out/log_394a.txt 2>/dev/null
G=$($P -I -c "
import json
d=json.load(open('$C/phase394/out/log_394a.txt'))
o=' '.join(e.get('data','') for e in d if e.get('stream_name')=='stdout')
need=['GATE 1 (pool side) PASSED','GATE 2 (pool side) PASSED','GATE 3a PASSED','GATE 3b PASSED']
print('ALLPASS' if all(n in o for n in need) else 'MISSING:'+','.join(n for n in need if n not in o))
" 2>&1)
echo "394a gate check: $G"
if [ "$G" != "ALLPASS" ]; then echo "394b NOT pushed -- 394a's gates did not all pass"; exit 1; fi
for i in $(seq 1 240); do
  o=$($P -I $C/phase394/push394b.py push 2>&1)
  if echo "$o" | grep -q '"hasError": false'; then echo "=== 394b pushed ==="; break; fi
  echo "[$i] 394b push refused: $(echo "$o" | grep -o '"error": "[^"]*"' | head -1)"
  sleep 60
done
for i in $(seq 1 300); do
  s=$($P -I $C/phase394/push394b.py status 2>&1 | grep -o '"status": "[a-zA-Z]*"' | head -1)
  echo "[$i] 394b $s"
  case "$s" in *complete*|*error*|*cancel*) echo "FINISHED 394b: $s"; break;; esac
  sleep 45
done
$P -I $C/phase394/push394b.py output 2>&1 | tail -3
mv $C/phase394/out/log.txt $C/phase394/out/log_394b.txt 2>/dev/null
echo DONE394B
