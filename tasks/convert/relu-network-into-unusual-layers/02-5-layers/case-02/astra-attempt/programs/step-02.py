# WHY: Verify weight identities and compute box-wide interval bounds, without evaluating any input.
import numpy as np
W1, b1 = W["src_W1"], W["src_b1"]
W2, b2 = W["src_W2"], W["src_b2"]
lo, hi = W["box_lo"], W["box_hi"]
aff_lo = np.maximum(W1, 0) @ lo + np.minimum(W1, 0) @ hi + b1
aff_hi = np.maximum(W1, 0) @ hi + np.minimum(W1, 0) @ lo + b1
hlo, hhi = np.maximum(aff_lo, 0), np.maximum(aff_hi, 0)
qlo = np.maximum(W2, 0) @ hlo + np.minimum(W2, 0) @ hhi + b2
qhi = np.maximum(W2, 0) @ hhi + np.minimum(W2, 0) @ hlo + b2
print("First-affine interval bounds:\n", np.stack([aff_lo, aff_hi], axis=1))
print("Second-affine interval bounds:\n", np.stack([qlo, qhi], axis=1))
assert np.array_equal(W2[2], -2*W2[0]) and b2[2] == -2*b2[0]
assert np.array_equal(W2[4], -W2[3]) and b2[4] == -b2[3]
pairs = [(11, 0, -8), (15, 3, -2), (10, 5, -1),
         (8, 6, -0.5), (13, 12, -1)]
for i, j, r in pairs:
    assert np.array_equal(W1[i], r*W1[j]) and b1[i] == r*b1[j]
print("Opposite-pair identities verified:", pairs)
print("q1 lower bound:", qlo[1])
print("Output-0 base lower bound:", 266 - 2*qhi[1] + 2*qlo[3])
print("Output-1 r=q5/4 lower bound:", qlo[5]/4, "(must exceed -96)")
print("Output-2 base lower bound:", qlo[1] + 1)
assert qlo[1] > 0
assert 266 - 2*qhi[1] + 2*qlo[3] > 0
assert qlo[5]/4 > -96
print("Head formulas certified:",
      "y0=266-2*q1+2*q3+3*abs(q3); y1=32+relu(q5/4); y2=1+q1+2*abs(q0)")
