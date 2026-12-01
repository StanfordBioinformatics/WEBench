#!/bin/bash
# WEB verifier: grades /app/submission/recipe.json (declared artifact) against the private instance bank.
mkdir -p /logs/verifier
export PYTHONPATH=/tests/runtime
export WEB_HUNT_DATA=/tests/data
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2  # match the 2-CPU container quota (avoids BLAS oversubscription)
python3 -m weight_hunt.harbor.grade \
  --private /tests/private \
  --recipe /app/submission/recipe.json \
  --forward-log /opt/oracle/state/requests.jsonl \
  --out /logs/verifier
status=$?
if [ ! -f /logs/verifier/reward.txt ]; then
  echo "grader failed with status $status" > /logs/verifier/grader_error.txt
  echo 0 > /logs/verifier/reward.txt
fi
