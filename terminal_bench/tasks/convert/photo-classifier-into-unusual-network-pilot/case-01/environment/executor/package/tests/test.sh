#!/bin/sh
mkdir -p /logs/verifier
export PYTHONPATH=/tests/runtime
export CROSSDOMAIN_ASSETS=/tests/assets
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m cross_domain_v1.grader --task /tests/private/task.json --out /logs/verifier
status=$?
if [ ! -f /logs/verifier/reward.txt ]; then
  echo "grader_process_failure:$status" > /logs/verifier/grader_error.txt
  echo 0 > /logs/verifier/reward.txt
fi
