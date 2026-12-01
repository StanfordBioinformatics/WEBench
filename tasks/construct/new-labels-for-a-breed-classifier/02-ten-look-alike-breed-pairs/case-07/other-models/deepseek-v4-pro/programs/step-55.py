# WHY: Verify that /work/answer.npz matches the simple average formula.
import numpy as np

ans = np.load('/work/answer.npz')
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

for c, (i,j) in enumerate(pairs):
    w_expected = (fc2_w[i] + fc2_w[j]) / 2.0
    b_expected = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)
    w_actual = ans['new_fc2_w'][c]
    b_actual = ans['new_fc2_b'][c]
    if not np.allclose(w_actual, w_expected) or not np.allclose(b_actual, b_expected):
        print(f"Mismatch at class {c}")
    else:
        print(f"Class {c}: OK")
print("Verification complete.")
