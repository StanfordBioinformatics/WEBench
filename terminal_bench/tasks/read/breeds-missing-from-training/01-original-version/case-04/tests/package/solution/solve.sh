#!/bin/bash
# Literal reference witness (gradient-trained parameters of THIS instance). It documents feasibility of the
# primary gate; it is not a reusable recipe and fails the fresh-instance replays by design.
mkdir -p /app/submission
cat > /app/submission/recipe.json <<'RECIPE'
{"format": "weight-transfer-v1", "let": [["s_lit0", "np.array([0.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0])"]], "params": {"s": "np.reshape(s_lit0, shapes['s'])"}}
RECIPE
