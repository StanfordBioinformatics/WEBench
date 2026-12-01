# WHY: Run the code to see the correlations.
import numpy as np
fc2_w = W['fc2_w']
g1 = [0,5,7,10]
print("Group1:")
for i in g1:
    for j in g1:
        if i < j:
            c = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"  {i} vs {j}: {c:.4f}")
g2 = [1,2,6,11]
print("Group2:")
for i in g2:
    for j in g2:
        if i < j:
            c = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"  {i} vs {j}: {c:.4f}")
# Also check unaffected:
un = [3,4,8,9]
print("Unaffected:")
for i in un:
    for j in un:
        if i < j:
            c = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"  {i} vs {j}: {c:.4f}")
