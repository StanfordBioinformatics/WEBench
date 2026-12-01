# WHY: Compute effective linear classifier weights (ignoring ReLU) and analyze within-group similarities.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # 12,128
fc1_w = np.array(W['fc1_w'])  # 128,128
fc1_b = np.array(W['fc1_b'])  # 128
fc2_b = np.array(W['fc2_b'])  # 12

# Effective weights: w_eff = fc2_w @ fc1_w  (12,128)
w_eff = fc2_w @ fc1_w
# Effective bias: b_eff = fc2_w @ fc1_b + fc2_b
b_eff = fc2_w @ fc1_b + fc2_b

print("Effective bias:")
for i in range(12):
    print(f"  {i}: {b_eff[i]:.6f}")

print("\nEffective weight norms:")
norms_eff = np.linalg.norm(w_eff, axis=1)
for i in range(12):
    print(f"  {i}: {norms_eff[i]:.6f}")

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    for i in idxs:
        print(f"  {i}: eff_bias={b_eff[i]:.6f}, eff_norm={norms_eff[i]:.6f}")
    print("  Cosine similarities (effective weights):")
    for i in range(len(idxs)):
        for j in range(i+1, len(idxs)):
            cos = np.dot(w_eff[idxs[i]], w_eff[idxs[j]]) / (norms_eff[idxs[i]]*norms_eff[idxs[j]] + 1e-10)
            print(f"    {idxs[i]}-{idxs[j]}: {cos:.6f}")
