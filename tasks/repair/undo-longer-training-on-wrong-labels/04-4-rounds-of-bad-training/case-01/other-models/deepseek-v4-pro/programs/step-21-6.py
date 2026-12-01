# WHY: Compute the SVD of the logit matrix A = W2 @ W1 and see how it relates to M.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
A = fc2_w @ fc1_w  # 12x128
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("A singular values:", s)
print("U (12x12):\n", U)

M = W['mislabel_matrix']
# Check if the columns of U corresponding to large singular values align with the structure of M.
# For instance, the first few left singular vectors might correspond to the mislabeling groups.
# Let's see the dot product between U[:,0] and the indicator vectors of the groups.
group1 = np.array([1,0,0,0,0,1,0,1,0,0,1,0])  # breeds that map to 0? Actually breeds 0,5,7,10 map to 0.
group2 = np.array([0,1,1,0,0,0,1,0,0,0,0,1])  # breeds 1,2,6,11 map to 11.
print("group1:", group1)
print("group2:", group2)
print("U[:,0] dot group1:", np.dot(U[:,0], group1))
print("U[:,0] dot group2:", np.dot(U[:,0], group2))
print("U[:,1] dot group1:", np.dot(U[:,1], group1))
print("U[:,1] dot group2:", np.dot(U[:,1], group2))
# Not obviously aligned.

# Maybe we can find a linear transformation T such that T A is "healthy". What properties should healthy A have?
# Healthy A should be such that for any g, the predicted class is correct. That's not a weight property.
