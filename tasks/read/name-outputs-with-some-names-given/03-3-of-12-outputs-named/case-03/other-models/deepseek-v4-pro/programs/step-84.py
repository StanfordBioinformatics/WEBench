# WHY: Compute projection of each unit onto the mean of known dog units in W_eff to identify cats.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
dog_units = [2, 4, 5]
dog_mean = np.mean(W_eff[dog_units], axis=0)
dog_mean_norm = dog_mean / np.linalg.norm(dog_mean)

for i in range(12):
    proj = np.dot(W_eff[i], dog_mean_norm) / np.linalg.norm(W_eff[i])
    print(f"unit {i}: {proj:.4f}")
