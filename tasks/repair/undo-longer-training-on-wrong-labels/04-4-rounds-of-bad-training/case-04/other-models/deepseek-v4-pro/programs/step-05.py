# WHY: Explore relationship between fc2 row statistics and biases to see if we can estimate healthy biases.
import numpy as np
W2 = W['fc2_w']
b2 = W['fc2_b']
row_means = np.mean(W2, axis=1)
row_norms = np.linalg.norm(W2, axis=1)
print("Row means:", row_means)
print("Row norms:", row_norms)
print("Biases:", b2)
# Check correlation
print("Correlation mean vs bias:", np.corrcoef(row_means, b2)[0,1])
print("Correlation norm vs bias:", np.corrcoef(row_norms, b2)[0,1])

# Also check the unaffected classes: indices 0,1,4,7
unaff = [0,1,4,7]
print("\nUnaffected means:", row_means[unaff])
print("Unaffected biases:", b2[unaff])
# Affected groups
groupA = [2,3,8,10]
groupB = [5,6,9,11]
print("Group A means:", row_means[groupA])
print("Group A biases:", b2[groupA])
print("Group B means:", row_means[groupB])
print("Group B biases:", b2[groupB])
