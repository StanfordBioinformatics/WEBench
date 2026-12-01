# WHY: Generate 10 random alpha vectors for the first layer bias correction in the d_j subspace.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
fc1_b = W['fc1_b']

# Compute d_j = W1^T @ W2[j] for each class
d = np.zeros((128, 12))
for j in range(12):
    d[:, j] = fc1_w.T @ fc2_w[j]

# Create U1 from these 12 directions
U1 = d  # 128x12

# Generate random alpha vectors
rng = np.random.default_rng(42)
alphas = []
for i in range(16):
    # alpha in range [-2, 2]? Actually, we want to increase affected non-target biases.
    # We can try alpha that is positive for affected classes and negative for target classes.
    alpha = rng.normal(0, 0.5, 12)  # start with small
    alphas.append(alpha)

# Save candidates
for i, alpha in enumerate(alphas):
    V1 = np.zeros((12, 129))
    V1[:, -1] = alpha  # last column is bias
    # Keep W2 as in answer_flip2? Actually, we can combine with flip2.
    # But for this experiment, let's just test the effect of first layer bias alone, with W2 unchanged? 
    # Or we can use flip2's W2. Let's use flip2's W2.
    # Load flip2's W2 edit from its file? We don't have it in memory. Let's recompute.
    # We'll just save U1, V1 for now; we can combine later.
    np.savez(f'/work/alpha_cand_{i}.npz', U1=U1, V1=V1, 
             U2=np.eye(12), V2=np.zeros((12,129)))
print("Saved 16 alpha candidates")
