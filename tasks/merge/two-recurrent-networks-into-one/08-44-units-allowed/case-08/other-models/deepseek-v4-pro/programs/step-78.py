# WHY: Compute CCA between A and B hidden states to find shared subspace, then design shared + private reduced GRU.
import numpy as np

# Load state data from 16 sequences
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)

n, T, H = A_state.shape
N = n * T

A_flat = A_state.reshape(N, H)
B_flat = B_state.reshape(N, H)

# Center
A_mean = np.mean(A_flat, axis=0)
B_mean = np.mean(B_flat, axis=0)
Ac = A_flat - A_mean
Bc = B_flat - B_mean

# Compute CCA via SVD of sqrt(Sigma_AA)^{-1} Sigma_AB sqrt(Sigma_BB)^{-1}
Sigma_AA = (Ac.T @ Ac) / (N-1) + np.eye(H)*1e-8
Sigma_BB = (Bc.T @ Bc) / (N-1) + np.eye(H)*1e-8
Sigma_AB = (Ac.T @ Bc) / (N-1)

# Compute matrix M = Sigma_AA^{-1/2} Sigma_AB Sigma_BB^{-1/2}
# Use Cholesky for inverse sqrt
L_A = np.linalg.cholesky(Sigma_AA)  # lower
L_B = np.linalg.cholesky(Sigma_BB)
# Sigma_AA^{-1/2} = L_A^{-T}
inv_L_A = np.linalg.inv(L_A).T  # This is Sigma_AA^{-1/2}
inv_L_B = np.linalg.inv(L_B).T
M = inv_L_A @ Sigma_AB @ inv_L_B.T  # shape (64,64)

U, S, Vt = np.linalg.svd(M, full_matrices=False)
# Canonical correlations are S
print("Canonical correlations (top 15):", S[:15])
# Directions in original space:
# For A: A_dirs = inv_L_A @ U  (each column is a direction)
# For B: B_dirs = inv_L_B @ Vt.T
A_dirs = inv_L_A @ U  # (64,64)
B_dirs = inv_L_B @ Vt.T  # (64,64)

# The canonical variates are: z_A = A_dirs.T @ Ac (for each sample), z_B = B_dirs.T @ Bc
# The first K_s canonical variates are highly correlated.

# Choose K_s shared dimensions
K_s = 8
# Shared basis for A: first K_s columns of A_dirs
U_As = A_dirs[:, :K_s]  # (64, K_s)
U_Bs = B_dirs[:, :K_s]  # (64, K_s)

# Private subspaces: for each source, take the remaining variance after projecting out the shared components.
# We can do PCA on the residual after regressing out the shared variates.
# Actually, the private subspace for A is the orthogonal complement of U_As within the row space of A's state? 
# We can just take the remaining canonical directions (K_s+1..end) as private, but they are orthogonal in a different metric. Simpler: use PCA on the residual after subtracting the shared component prediction.

# Predicted A from shared variates: A_shared = Ac @ U_As @ U_As.T? No, U_As is not orthonormal. The shared variates are z_s = U_As^T Ac? Not exactly; the canonical variates are defined with the metric Sigma_AA^{-1}. The projection onto the shared subspace in the original space is: h_shared = Sigma_AA U_As (U_As^T Sigma_AA U_As)^{-1} U_As^T h? This is getting complicated.

# Alternative: Just use the canonical variates as the shared state. In the reduced GRU, the shared units will represent the canonical variates of A (or an average). Since the canonical correlations are high, B's corresponding variates can be well approximated by a linear function of A's variates.

# Let's take a simpler approach: we'll create a shared GRU that approximates the average of the two sources in the shared subspace, and then add private units for each source's residual.

# Actually, we can treat the combined system as a single GRU with state [z_s; z_a; z_b]. The dynamics of the shared part should be driven by both A and B's gates? This is complex.

# Given time, maybe we can just use the covariance-based candidate with K_A=26, K_B=18 and hope it's below 0.05? But it was 0.18. We need much lower.

# Let's think differently: The error we got (0.15) is the normalized RMS error over all steps. The gate requires E <= 0.05. That's a factor of 3 improvement needed.

# Perhaps we can do better by using more sequences to estimate the linear corrections. We have only used 16 sequences. We can generate more sequences and run A and B on them to get more data. We have 38 passes left. We can generate 5 more batches of 8 sequences, run A and B on them (cost: 5 batches * 2 networks = 10 samples per pass, we can do 16 samples per pass, so 1 pass per batch? Actually, each pass can take at most 16 samples. A and B on 8 sequences = 16 samples. So each batch costs 1 pass. We can run 5 more batches, giving us 40 more sequences, total 56 sequences. That might improve the linear correction.

# Also, we can include quadratic terms in the correction (using summary statistics like second moments). Since we have summary statistics (covariance), we can compute the optimal linear correction as we did, but we could also include polynomial terms by computing higher-order moments? But that might be considered fitting if we optimize over the data? Actually, using summary statistics like covariance and cross-covariance is allowed. Using higher-order moments (like coskewness) would also be summary statistics, but computing the optimal polynomial correction might require solving a least-squares problem on the data, which is fitting. However, we can compute the necessary moments (mean, covariance, and maybe E[h_i h_j h_k]) and then solve for the best quadratic correction using those moments. That would be allowed because we're only using summary statistics of the data, not the data itself. But it's a gray area.

# Let's first try with more data: we have inputs_batch0..4 already generated. We need to run A and B on them. We already ran on batch0 (pass12). Let's run on batches 1,2,3,4.

# We'll do:
# pass: A and B on inputs_batch1.npy
# pass: A and B on inputs_batch2.npy
# pass: A and B on inputs_batch3.npy
# pass: A and B on inputs_batch4.npy

# Then we'll have 5 more batches (8 seq each) + the original 2 batches = 7 batches = 56 sequences. We can then recompute the linear corrections with more data.

# Let's do that.
