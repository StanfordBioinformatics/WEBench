# WHY: Compute centered fc2_w rows and their norms, and pairwise angles after centering by the global mean.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # 12,128
mean_row = np.mean(fc2_w, axis=0)
centered = fc2_w - mean_row
norms_cent = np.linalg.norm(centered, axis=1)
print("Centered row norms:")
for i in range(12):
    print(f"  {i}: {norms_cent[i]:.6f}")

# Cosine matrix of centered rows
cos_cent = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        cos_cent[i,j] = np.dot(centered[i], centered[j]) / (norms_cent[i]*norms_cent[j] + 1e-10)
print("\nCentered cosine matrix:")
for i in range(12):
    print(f"  {i}: {[round(cos_cent[i,j],3) for j in range(12)]}")
