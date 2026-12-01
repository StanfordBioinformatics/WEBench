# WHY: Analyze the weight vectors of known group 3 units to find the third unit and distinguish breeds within groups.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']

# Normalized rows
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

# Known group 3: units 4 (Saint Bernard, breed 8) and 5 (Pit Bull, breed 1).
v4 = fc2_n[4]
v5 = fc2_n[5]
# The third unit in this group should be similar to both? Or maybe it's orthogonal?
# Let's compute the projection of each other unit onto the plane of v4 and v5, and also the component orthogonal.
# The third unit should lie near this plane and have high similarity to at least one of them?
# Actually, in a group of 3 look-alike breeds, they might be somewhat similar but with differences.
# Let's compute the similarity of all units to the average of v4 and v5.
v_avg = (v4 + v5) / np.linalg.norm(v4 + v5)
print("Similarity of each unit to the average of units 4 and 5:")
for i in range(12):
    sim = np.dot(fc2_n[i], v_avg)
    print(f" unit {i}: {sim:.4f}")

# Also compute the distance to the plane.
A = np.stack([v4, v5], axis=1)
ATA = A.T @ A
ATA_inv = np.linalg.inv(ATA)
P = A @ ATA_inv @ A.T
print("\nDistance of each unit to the plane of units 4 and 5 (cosine distance):")
for i in range(12):
    v = fc2_n[i]
    proj = P @ v
    dist = np.linalg.norm(v - proj)
    print(f" unit {i}: dist={dist:.4f}")

# The third unit should have small distance. Candidates: unit 1 dist=0.938, unit 3 dist=0.875, unit 6 dist=0.909, unit 11 dist=0.885. Not very small.
# Maybe the group is not perfectly captured by a plane; the three vectors might be roughly equiangular.
# Let's see the similarity matrix again: unit 4 has high sim with unit 11 (0.416), unit 8 (0.256), unit 9 (0.183). 
# Unit 5 has high sim with unit 0 (0.278), unit 9 (0.263), unit 6 (0.206).
# This is messy.

# Let's look at the similarity in W_eff space.
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_eff_n = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
sim_eff = W_eff_n @ W_eff_n.T
print("\nSimilarity matrix (W_eff):")
print(np.array_str(sim_eff, precision=3, suppress_small=True))

# For unit 4:
print("\nTop similarities for unit 4 (Saint Bernard) in W_eff:")
idx = np.argsort(-sim_eff[4])
for i in idx[:6]:
    print(f" unit {i}: {sim_eff[4,i]:.4f}")

# For unit 5:
print("\nTop similarities for unit 5 (Pit Bull) in W_eff:")
idx = np.argsort(-sim_eff[5])
for i in idx[:6]:
    print(f" unit {i}: {sim_eff[5,i]:.4f}")

# For unit 2:
print("\nTop similarities for unit 2 (Pomeranian) in W_eff:")
idx = np.argsort(-sim_eff[2])
for i in idx[:6]:
    print(f" unit {i}: {sim_eff[2,i]:.4f}")
