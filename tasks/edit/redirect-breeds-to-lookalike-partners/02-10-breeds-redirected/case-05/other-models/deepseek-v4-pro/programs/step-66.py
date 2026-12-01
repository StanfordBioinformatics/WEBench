# WHY: Check answer.npz for any issues.
import numpy as np
ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
w = ans['new_fc2_w']
b = ans['new_fc2_b']
print("w shape:", w.shape)
print("b shape:", b.shape)
print("w min, max:", w.min(), w.max())
print("b min, max:", b.min(), b.max())
print("any nan in w:", np.any(np.isnan(w)))
print("any nan in b:", np.any(np.isnan(b)))
print("any inf in w:", np.any(np.isinf(w)))
print("any inf in b:", np.any(np.isinf(b)))
print("max abs w:", np.max(np.abs(w)))
print("max abs b:", np.max(np.abs(b)))
