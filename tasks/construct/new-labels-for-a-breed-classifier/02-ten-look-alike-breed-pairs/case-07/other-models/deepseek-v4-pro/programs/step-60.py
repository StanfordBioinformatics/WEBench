# WHY: Finalize submission with the simple candidate (average weights, bias + log(2)).
# This is the first-order Taylor expansion of the log-sum-exp at the point where all
# original logits are equal. It ensures that the new logits exactly match LSE at that
# point and are a linear approximation elsewhere.
import numpy as np

# Verify the current /work/answer.npz is the simple candidate.
ans = np.load('/work/answer.npz')
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

for c, (i,j) in enumerate(pairs):
    w_exp = (fc2_w[i] + fc2_w[j]) / 2.0
    b_exp = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
    assert np.allclose(ans['new_fc2_w'][c], w_exp), f"Mismatch w at class {c}"
    assert np.allclose(ans['new_fc2_b'][c], b_exp), f"Mismatch b at class {c}"
print("Candidate is the simple average. Ready to submit.")
