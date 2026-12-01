# WHY: Decompose the space of fc2_w rows to find directions that separate groups.
import numpy as np

fc2_w = W['fc2_w']
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

known = [2,4,5]  # Pom, Saint Bernard, Pit Bull (all dogs)
unknown = [i for i in range(12) if i not in known]

# Dog mean
dog_mean = np.mean(fc2_n[known], axis=0)
dog_mean /= np.linalg.norm(dog_mean)

proj_dog = fc2_n @ dog_mean
print("Projection onto dog mean:")
for i in range(12):
    print(f" unit {i}: {proj_dog[i]:.4f}")

# PCA on all 12 normalized vectors
U, S, Vt = np.linalg.svd(fc2_n, full_matrices=False)
print("\nSingular values:", S)
print("U matrix (first 3 columns):")
for i in range(12):
    print(f" unit {i}: {U[i,0]:.4f}, {U[i,1]:.4f}, {U[i,2]:.4f}")
