# WHY: Compute projections of fc2_w rows onto various difference directions to infer breed assignments.
import numpy as np

fc2_w = W['fc2_w']

# Directions
d_BR = fc2_w[0] - fc2_w[3]  # Birman - Ragdoll
d_BS = fc2_w[0] - fc2_w[4]  # Birman - Siamese
d_RS = fc2_w[3] - fc2_w[4]  # Ragdoll - Siamese
d_GSP = fc2_w[5] - (fc2_w[6] + fc2_w[8])/2  # GSP from mean of other two in group D

def proj(v, d):
    return np.dot(v, d) / np.linalg.norm(d)

print("Projections onto Birman-Ragdoll direction (d_BR):")
for u in range(12):
    print(f"Unit {u}: {proj(fc2_w[u], d_BR):.4f}")

print("\nProjections onto Birman-Siamese direction (d_BS):")
for u in range(12):
    print(f"Unit {u}: {proj(fc2_w[u], d_BS):.4f}")

print("\nProjections onto GSP - mean(Leon, Staffie) direction:")
for u in range(12):
    print(f"Unit {u}: {proj(fc2_w[u], d_GSP):.4f}")

# Also compute the distance between unit6 and unit5 vs unit8 and unit5 in effective space
W_eff = fc2_w @ W['fc1_w']
print("\nEuclidean distances in effective space:")
print(f"d_eff(5,6) = {np.linalg.norm(W_eff[5] - W_eff[6]):.4f}")
print(f"d_eff(5,8) = {np.linalg.norm(W_eff[5] - W_eff[8]):.4f}")
print(f"d_eff(6,8) = {np.linalg.norm(W_eff[6] - W_eff[8]):.4f}")

# Cosine similarities in effective space
norms = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms[norms==0] = 1
W_eff_n = W_eff / norms
print("\nEffective cosine similarities:")
print(f"5-6: {np.dot(W_eff_n[5], W_eff_n[6]):.4f}")
print(f"5-8: {np.dot(W_eff_n[5], W_eff_n[8]):.4f}")
print(f"6-8: {np.dot(W_eff_n[6], W_eff_n[8]):.4f}")
