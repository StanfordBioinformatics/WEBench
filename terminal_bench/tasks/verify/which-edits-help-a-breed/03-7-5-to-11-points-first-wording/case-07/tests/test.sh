#!/bin/bash
# WEBench verifier: grades the file at the submission path with the task's own grader (grade.py).
mkdir -p /logs/verifier
cd /tests && python3 /tests/grade.py
status=$?
if [ ! -f /logs/verifier/reward.txt ]; then
  echo "grader failed with status $status" > /logs/verifier/grader_error.txt
  echo 0 > /logs/verifier/reward.txt
fi
