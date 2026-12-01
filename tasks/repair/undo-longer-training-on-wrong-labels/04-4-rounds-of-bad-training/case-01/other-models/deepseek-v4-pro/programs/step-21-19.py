# WHY: Print the correlations within the mislabel groups.
import numpy as np
fc2_w = W['fc2_w']
print("Group1 (0,5,7,10) cosine similarities:")
g1 = [0,5,7,10]
for i in g1:
    for j in g1:
        if i<j:
            c = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"{i}-{j}: {c:.4f}")
print("Group2 (1,2,6,11) cosine similarities:")
g2 = [1,2,6,11]
for i in g2:
    for j in g2:
        if i<j:
            c = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i])*np.linalg.norm(fc2_w[j]))
            print(f"{i}-{j}: {c:.4f}")
