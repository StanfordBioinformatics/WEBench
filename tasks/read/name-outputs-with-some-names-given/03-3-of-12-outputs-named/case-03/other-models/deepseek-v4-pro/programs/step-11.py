# WHY: Analyze the subspace of group 3 (units 4 and 5) to find the third unit in that group.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
# Normalize rows to unit vectors for some analyses
fc2_w_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

# Known group 3: units 4 (Saint Bernard) and 5 (Pit Bull)
v4 = fc2_w_norm[4]
v5 = fc2_w_norm[5]

# Compute the projection of each other unit onto the plane spanned by v4 and v5.
# Actually, let's compute the distance to the line or plane.
# First, the vector from v5 to v4:
diff = v4 - v5
# For each other unit i, compute the component orthogonal to the span of v4 and v5.
# We can use the Gram-Schmidt: the plane has basis u1 = v4, u2 = v5 - (v5·v4) v4 (normalized). 
# Then the distance from a vector v to the plane is the norm of v minus its projection onto the plane.
# Let's compute the distance of each unit's vector to the subspace spanned by v4 and v5.
# First, compute the projection matrix onto the 2D subspace.
# Basis matrix A of size 128x2: columns v4, v5. But they are not orthogonal.
A = np.stack([v4, v5], axis=1)  # 128x2
# Projection matrix P = A @ inv(A.T @ A) @ A.T
ATA = A.T @ A  # 2x2
ATA_inv = np.linalg.inv(ATA)
P = A @ ATA_inv @ A.T
# For each unit i, distance to plane = ||v_i - P @ v_i||
print("Distance of each unit's normalized fc2_w to the plane of units 4 and 5:")
for i in range(12):
    v = fc2_w_norm[i]
    proj = P @ v
    dist = np.linalg.norm(v - proj)
    print(f"  unit {i}: dist={dist:.4f}, norm of proj={np.linalg.norm(proj):.4f}")

# Also compute the absolute cosine similarity with the difference vector?
print("\nCosine similarity with difference vector (v4 - v5):")
for i in range(12):
    sim = np.dot(fc2_w_norm[i], diff) / (np.linalg.norm(diff) + 1e-10)
    print(f"  unit {i}: {sim:.4f}")
