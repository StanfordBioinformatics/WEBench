# WHY: Compute difference vectors between fc2_w rows of known units and see if they reveal group structure.
import numpy as np

fc2_w = W['fc2_w']
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

# Known group 3: units 4 and 5
d45 = fc2_n[4] - fc2_n[5]
print("Norm of difference between unit 4 and 5:", np.linalg.norm(d45))
# Cosine similarity between d45 and each unit?
print("Cosine sim of d45 with each unit:")
for i in range(12):
    sim = np.dot(fc2_n[i], d45) / (np.linalg.norm(d45) + 1e-10)
    print(f" unit {i}: {sim:.4f}")
