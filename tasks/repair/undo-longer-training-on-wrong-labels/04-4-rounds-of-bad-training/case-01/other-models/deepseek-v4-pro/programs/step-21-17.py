# WHY: Examine the correlations among the rows of W2 for the group {0,5,7,10} and {1,2,6,11}.
import numpy as np
fc2_w = W['fc2_w']
# Group1
idx1 = [0,5,7,10]
for i in range(4):
    for j in range(i+1,4):
        cos = np.dot(fc2_w[idx1[i]], fc2_w[idx1[j]]) / (np.linalg.norm(fc2_w[idx1[i]])*np.linalg.norm(fc2_w[idx1[j]]))
        print(f"cos between {idx1[i]} and {idx1[j]}: {cos:.4f}")
# Group2
idx2 = [1,2,6,11]
for i in range(4):
    for j in range(i+1,4):
        cos = np.dot(fc2_w[idx2[i]], fc2_w[idx2[j]]) / (np.linalg.norm(fc2_w[idx2[i]])*np.linalg.norm(fc2_w[idx2[j]]))
        print(f"cos between {idx2[i]} and {idx2[j]}: {cos:.4f}")
