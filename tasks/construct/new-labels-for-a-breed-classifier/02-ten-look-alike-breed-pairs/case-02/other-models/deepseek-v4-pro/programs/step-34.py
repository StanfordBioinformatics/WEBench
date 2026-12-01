# WHY: Refine biases of the average-weight candidate by minimizing the expected cross-entropy under the estimated Gaussian mixture model.
# This uses only weight-derived quantities (s, mu_i) and is allowed.

import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
dim = 128
n_classes = 10
n_breeds = 20

# Pairs and breed->class mapping
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(n_breeds)])

# Estimate s from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
s_est = sloe  # actually slope is s
print("Using s =", s_est)

# Compute mu_i = s_est * fc2_w
mu = s_est * fc2_w  # (20, 128)

# Fixed weights: average of the two original weights
W_fixed = np.array([(fc2_w[i] + fc2_w[j]) / 2.0 for i,j in pairs])  # (10, 128)

# Function to compute expected loss and gradient for a given bias vector b
def expected_loss_and_grad(b):
    # b: (10,)
    # Compute for each component i
    # g_i = W_fixed @ mu[i] + b
    G = mu @ W_fixed.T + b  # (20, 10) logits means
    P = softmax(G, axis=1)  # (20, 10)
    
    # Loss term1: -log P[i, c(i)]
    term1 = -np.log(P[np.arange(n_breeds), correct])  # (20,)
    
    # Loss term2: (s/2) * (A - B) for each component, but we need average
    # A_i = sum_k P[i,k] * ||W_k||^2
    # B_i = || sum_k P[i,k] W_k ||^2
    W_norms_sq = np.sum(W_fixed**2, axis=1)  # (10,)
    A = P @ W_norms_sq  # (20,)
    V = P @ W_fixed  # (20, 128) weighted average of W rows
    B = np.sum(V**2, axis=1)  # (20,)
    term2 = (s_est / 2.0) * (A - B)  # (20,)
    
    loss = np.mean(term1 + term2)
    
    # Gradient of loss w.r.t. b
    # d(term1)/db_k = (1/20) sum_i (P[i,k] - e_{c(i),k})
    dterm1_db = np.mean(P - np.eye(n_classes)[correct], axis=0)  # (10,)
    
    # d(term2)/db_k = (1/20) sum_i d(term2_i)/dg_i * dg_i/db_k = (1/20) sum_i d(term2_i)/dg_{i,k}
    # d(term2_i)/dg_{i,k} = (s/2) * [ dA_i/dg_k - dB_i/dg_k ]
    # We derived earlier:
    # dA_i/dg_k = P[i,k] * ( ||W_k||^2 - A_i )
    # dB_i/dg_k = 2 P[i,k] * ( V_i · W_k - B_i )
    # So d(term2_i)/dg_k = (s/2) * P[i,k] * [ ||W_k||^2 - A_i - 2 V_i·W_k + 2 B_i ]
    V_dot_W = V @ W_fixed.T  # (20, 10)  V_i · W_k
    dA_dg = P * (W_norms_sq[None, :] - A[:, None])  # (20,10)
    dB_dg = 2 * P * (V_dot_W - B[:, None])  # (20,10)
    dterm2_dg = (s_est / 2.0) * (dA_dg - dB_dg)  # (20,10)
    # Since g = W mu + b, dg/db = I, so d(term2)/db = mean over i of dterm2_dg[i, :]
    dterm2_db = np.mean(dterm2_dg, axis=0)  # (10,)
    
    grad = dterm1_db + dterm2_db
    return loss, grad

# Initial bias: Avg+log2
b_init = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
print("Initial b:", b_init)
loss0, grad0 = expected_loss_and_grad(b_init)
print("Initial loss:", loss0)
print("Initial grad:", grad0)

# Optimize b
# We'll provide a function that returns loss and grad
def fun(b):
    loss, grad = expected_loss_and_grad(b)
    return loss, grad

# Use L-BFGS-B
res = minimize(fun, b_init, jac=True, method='L-BFGS-B', options={'maxiter': 200})
print("Optimization result:", res.success, res.message)
print("Final loss:", res.fun)
b_opt = res.x
print("Optimized b:", b_opt)
print("Difference from initial:", b_opt - b_init)

# Evaluate on the 20 prototypes (original w_i) for sanity
logits_test = W_fixed @ fc2_w.T + b_opt[:, None]
pred_test = np.argmax(logits_test, axis=0)
acc_test = np.mean(pred_test == correct)
print("Self-accuracy on original w_i:", acc_test)

# Save candidate
np.savez('/work/answer_avg_optb.npz', new_fc2_w=W_fixed.astype(np.float64), new_fc2_b=b_opt.astype(np.float64))
print("Saved to /work/answer_avg_optb.npz")
