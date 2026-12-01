# WHY: Compute top similar units in W_eff space for known units 4 and 5.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
sim = W_eff_norm @ W_eff_norm.T

print("Top similar to unit 4 (Saint Bernard):")
idx = np.argsort(-sim[4])
for i in idx[:6]:
    print(f" unit {i}: {sim[4,i]:.4f}")

print("\nTop similar to unit 5 (Pit Bull):")
idx = np.argsort(-sim[5])
for i in idx[:6]:
    print(f" unit {i}: {sim[5,i]:.4f}")
