# WHY: Test the linear mixing hypothesis: W_faulty = W_healthy @ M^T, so W_healthy = W_faulty @ pinv(M^T).
import numpy as np
from numpy.linalg import pinv

M = W['mislabel_matrix'].T  # M is 12x12, but we defined mislabel_matrix[a,b]=1 if breed a labeled as b.
# Wait, we need to be careful about transposition. Let's use the given mislabel_matrix.
mislabel = W['mislabel_matrix']  # 12x12, mislabel[a,b]=1 if breed a carried label b.
# So row a = true breed, column b = label.
# If we have a one-hot vector for true breed e_a (12x1), the label is mislabel.T @ e_a? Actually, (mislabel.T @ e_a)_b = mislabel[a,b] = 1 if label is b. So label vector = mislabel.T @ true_breed.
# So the mixing from true breeds to labels is M_mix = mislabel.T.
M_mix = mislabel.T  # 12x12
print("M_mix:")
print(M_mix)
print("Rank:", np.linalg.matrix_rank(M_mix))

W2 = W['fc2_w']
b2 = W['fc2_b']

# Hypothesis: W2_faulty = M_mix @ W2_healthy? Actually, if labels = M_mix @ true_breeds, then under MSE, W_faulty = M_mix @ W_healthy.
# Because W_healthy maps features to true breeds, W_faulty maps features to labels = M_mix @ true_breeds, so W_faulty = M_mix @ W_healthy.
# So W_healthy = pinv(M_mix) @ W_faulty.
M_pinv = pinv(M_mix)
print("M_pinv:")
np.set_printoptions(precision=3, suppress=True)
print(M_pinv)

W2_est = M_pinv @ W2
b2_est = M_pinv @ b2

print("Estimated healthy W2 row norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(W2_est[i]):.4f}")

print("Estimated healthy b2:")
print(b2_est)

# Check if the estimated W2_est rows are orthogonal?
norm_est = np.linalg.norm(W2_est, axis=1, keepdims=True) + 1e-10
sim_est = (W2_est / norm_est) @ (W2_est / norm_est).T
print("Cosine similarity of estimated W2_healthy:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_est)

# Also check the unaffected rows: should be unchanged if hypothesis holds.
for i in [0,1,4,7]:
    print(f"Unaffected {i}: original norm={np.linalg.norm(W2[i]):.4f}, est norm={np.linalg.norm(W2_est[i]):.4f}")
    cos = np.dot(W2[i], W2_est[i]) / (np.linalg.norm(W2[i])*np.linalg.norm(W2_est[i]))
    print(f"  cosine between original and est: {cos:.4f}")
