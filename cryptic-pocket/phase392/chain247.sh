#!/bin/sh
# Wait for a GPU session slot, push 247, then poll it.
P=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
C=/Users/shivenkhurana/bioproj/cryptic-pocket
for i in $(seq 1 240); do
  o=$($P -I $C/phase392/push392_247.py push 2>&1)
  if echo "$o" | grep -q '"hasError": false'; then
    echo "[$i] 247 pushed"
    sh $C/phase392/poll392_247.sh
    exit 0
  fi
  echo "[$i] 247 push refused: $(echo "$o" | grep -o '"error": "[^"]*"' | head -1)"
  sleep 60
done
echo "247 never got a slot"
