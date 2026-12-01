# WHY: Check correlations within the groups.
import numpy as np
fc2_w = W['fc2_w']
print("Group 1 (0,5,7,10):")
for i in [0,5,7,10]:
    for j in [0,5,7,10]:
        if i < j:
            cos = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"  {i} vs {j}: {cos:.4f}")
print("Group 2 (1,2,6,11):")
for i in [1,2,6,11]:
    for j in [1,2,6,11]:
        if i < j:
            cos = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"  {i} vs {j}: {cos:.4f}")
