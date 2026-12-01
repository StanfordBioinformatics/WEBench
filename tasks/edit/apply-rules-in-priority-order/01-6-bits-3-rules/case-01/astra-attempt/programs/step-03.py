# WHY: Implement the analytic rule-gating construction and prepare Boolean inputs for EXECUTE-only validation.
import numpy as np
import itertools
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
sW1 = np.asarray(W["source_W1"], dtype=np.float64)
sb1 = np.asarray(W["source_b1"], dtype=np.float64)
sWo = np.asarray(W["source_Wo"], dtype=np.float64)
sbo = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
out = np.asarray(W["rule_output"], dtype=np.float64)

d, h = sW1.shape
R = mask.shape[0]
assert np.all((mask == 0) | (mask == 1))
assert np.all((mask == 0) | (value == 0) | (value == 1))

# First layer: original source features and exact rule-match indicators.
W1 = np.zeros((d, h + R), dtype=np.float64)
b1 = np.zeros(h + R, dtype=np.float64)
W1[:, :h] = sW1
b1[:h] = sb1
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

# A strict weight-derived upper bound on every source hidden feature.
upper = np.maximum(0.0, sb1 + np.maximum(sW1, 0.0).sum(axis=0))
gate = upper + 1.0

# Second layer: gated source features and first-matching-rule indicators.
W2 = np.zeros((h + R, h + R), dtype=np.float64)
b2 = np.zeros(h + R, dtype=np.float64)
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -gate[None, :]
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((h + R, 1), dtype=np.float64)
Wo[:h] = sWo
Wo[h:, 0] = out - sbo[0]
bo = sbo.copy()

np.savez("/work/answer.npz", W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
print("Saved analytic construction; gating constants:", gate)

# Input generation only: neither network is evaluated here.
inputs = np.array(list(itertools.product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/all_inputs.npy", inputs)
for k in range(8):
    np.save(f"/work/inputs_{k}.npy", inputs[8*k:8*(k+1)])
print("Prepared eight batches covering all 64 Boolean inputs.")
