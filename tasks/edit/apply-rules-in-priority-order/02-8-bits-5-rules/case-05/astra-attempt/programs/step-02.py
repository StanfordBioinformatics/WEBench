# WHY: Construct the analytically derived rule-editing network; no fitting or network evaluation.
import numpy as np

sW1 = np.asarray(W["source_W1"])
sb1 = np.asarray(W["source_b1"])
sWo = np.asarray(W["source_Wo"])
sbo = np.asarray(W["source_bo"])
mask = np.asarray(W["rule_mask"])
value = np.asarray(W["rule_value"])
rule_out = np.asarray(W["rule_output"])

d, h = sW1.shape
R = len(rule_out)
n = h + R
U = np.maximum(0.0, sb1 + np.maximum(sW1, 0.0).sum(axis=0))

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = sW1
b1[:h] = sb1
# Rule preactivation is 1 minus its number of mismatched constrained bits.
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -U[None, :]
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h] = sWo
Wo[h:, 0] = rule_out - sbo[0]
bo = np.array(sbo, dtype=np.float64, copy=True)

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz; parameters:", sum(a.size for a in tensors.values()))
print("Gating bounds:", U)
print("All coefficients are exact quarter-integers:",
      all(np.array_equal(4*a, np.rint(4*a)) for a in tensors.values()))

# Prepare verification inputs using rule logic only, not network behavior.
inputs = np.array([
    [1,0,1,0,0,0,0,0],
    [1,1,0,1,0,0,0,0],
    [0,0,0,0,0,0,0,0],
    [0,0,0,1,0,0,0,0],
    [1,0,0,0,1,0,0,0],
    [1,1,1,1,1,1,1,1],
    [0,1,0,0,1,0,1,0],
    [0,0,0,0,0,1,1,0],
], dtype=np.float64)
matches = np.all((mask[None, :, :] == 0) |
                 (inputs[:, None, :] == value[None, :, :]), axis=2)
first = np.where(matches.any(axis=1), matches.argmax(axis=1), -1)
np.save("/work/verification_inputs.npy", inputs)
print("Verification first-rule indices (-1 means unchanged):", first)
print("Verification match counts:", matches.sum(axis=1))
