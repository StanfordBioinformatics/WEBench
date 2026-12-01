# WHY: Implement the LDA-based analytic construction of new output layer.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128

# Step 1: Estimate s and K from linear regression of b_i on -0.5 ||w_i||^2
norms_sq = np.sum(fc2_w**2, axis=1)
# Fit: b = K - 0.5 s * norms_sq => b = a * (-0.5 norms_sq) + c, with a = s, c = K
A = -0.5 * norms_sq
# Linear regression
slope, intercept = np.polyfit(A, fc2_b, 1)  # slope = s, intercept = K
s_est = slope
K_est = intercept
print(f"Estimated s: {s_est:.6f}, K: {K_est:.6f}")
# Compute C_est = K_est - log(1/20)
log_prior_20 = np.log(1/20)
C_est = K_est - log_prior_20
print(f"Estimated C: {C_est:.6f}")

# Step 2: Compute μ_i = s_est * w_i
mu = s_est * fc2_w  # (20, 128)

# Pairs for the 10 merged classes
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]

# Step 3: For each pair, compute μ_k and δ_k
mu_k_list = []
delta_list = []
for i,j in pairs:
    mu_k = (mu[i] + mu[j]) / 2.0
    delta = mu[i] - mu[j]
    mu_k_list.append(mu_k)
    delta_list.append(delta)
mu_k_arr = np.array(mu_k_list)  # (10, 128)
delta_arr = np.array(delta_list)  # (10, 128)

# Step 4: Compute Σ_w = s_est * I + (1/40) * sum delta delta^T
# We'll compute w_k = Σ_w^{-1} μ_k using Woodbury
M = delta_arr.T  # (128, 10)
c = 1.0 / 40.0
# We need to invert the 10x10 matrix: (1/c) I + (1/s_est) M^T M
inv_c = 1.0 / c  # = 40
M_T_M = M.T @ M  # (10,10)
# The matrix to invert: inv_c * I + (1/s_est) M_T_M
mat = inv_c * np.eye(10) + (1.0 / s_est) * M_T_M
# Invert 10x10
mat_inv = np.linalg.inv(mat)  # (10,10)
# Now compute w_k for each μ_k: w_k = (1/s_est) μ_k - (1/s_est^2) M mat_inv M^T μ_k
# We can do for all k at once:
# mu_k_arr is (10,128); we need to apply the linear operator to each row.
# Compute M^T mu_k^T? Actually, we want w_k as a row vector.
# Let's compute w_k = (1/s_est) mu_k - (1/s_est^2) (mu_k @ M) mat_inv M^T
# mu_k @ M is (10,10): each row is μ_k^T M
mu_M = mu_k_arr @ M  # (10,10)
# Now compute correction term: (1/s_est^2) mu_M @ mat_inv @ M^T
# But mu_M @ mat_inv is (10,10), times M^T (10,128) gives (10,128)
correction = (1.0 / s_est**2) * (mu_M @ mat_inv) @ M.T
w_k = (1.0 / s_est) * mu_k_arr - correction
print("w_k shape:", w_k.shape)

# Step 5: Compute biases b_k = log(1/10) - 0.5 * sum(mu_k * w_k, axis=1) + C_est
log_prior_10 = np.log(1/10)
mu_w_prod = np.sum(mu_k_arr * w_k, axis=1)  # μ_k^T w_k for each k
b_k = log_prior_10 - 0.5 * mu_w_prod + C_est

print("b_k:", b_k)
print("w_k norms:", np.linalg.norm(w_k, axis=1))

# Step 6: Save candidate
np.savez('/work/answer_lda.npz', new_fc2_w=w_k.astype(np.float64), new_fc2_b=b_k.astype(np.float64))
print("Saved LDA candidate to /work/answer_lda.npz")

# Diagnostic: self-accuracy on the 20 original weight vectors (as h)
# Note: we are using the original w_i as h, not mu_i. But our model used h ~ N(μ, s I). 
# The prototypes for evaluation could be μ_i or w_i? Since the original classifier uses w_i·h + b_i,
# and we are evaluating on the original weight vectors as if they were h.
# Let's evaluate on the mu_i (which are s * w_i) and also on w_i.
# Actually, the network's fc1 features h are what we need. We don't know them.
# But we can see how our new layer classifies the original weight vectors w_i.
# That's just a sanity check.
test_h = fc2_w  # using original w_i as test h
logits_test = w_k @ test_h.T + b_k[:, None]  # (10,20)
pred_test = np.argmax(logits_test, axis=0)
# True merged classes for breeds 0..19
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
true_test = np.array([breed_to_class[u] for u in range(20)])
acc_test = np.mean(pred_test == true_test)
print("Self-accuracy on original w_i as h:", acc_test)
print("Predictions:", pred_test)
print("True:", true_test)

# Also test on mu_i = s * w_i
test_h_mu = mu
logits_test_mu = w_k @ test_h_mu.T + b_k[:, None]
pred_test_mu = np.argmax(logits_test_mu, axis=0)
acc_test_mu = np.mean(pred_test_mu == true_test)
print("Self-accuracy on mu_i as h:", acc_test_mu)
