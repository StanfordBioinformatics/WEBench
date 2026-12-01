# WHY: Compute distance of each unit to the subspace spanned by known dog units to identify cats vs dogs.
import numpy as np

fc2_w = W['fc2_w']
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

# Known dog units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)
dog_units = [2, 4, 5]
A = fc2_n[dog_units].T  # 128x3
Q, R = np.linalg.qr(A)  # orthonormal basis for dog subspace

dist_to_dog = np.zeros(12)
for i in range(12):
    v = fc2_n[i]
    proj = Q @ (Q.T @ v)
    dist = np.linalg.norm(v - proj)
    dist_to_dog[i] = dist
    print(f" unit {i}: dist={dist:.4f}")

print("\nSorted by distance:")
idx = np.argsort(dist_to_dog)
for i in idx:
    print(f" unit {i}: dist={dist_to_dog[i]:.4f}")
