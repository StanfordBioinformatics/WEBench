# WHY: Implement knowledge distillation from the original 20-class classifier to a 10-class classifier using relu prototypes.
import numpy as np
from scipy.optimize import minimize

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# Prototypes: relu of each original weight vector
H = np.maximum(0, fc2_w)  # (20, 128)

# Compute original logits for each prototype
Z = H @ fc2_w.T + fc2_b  # (20, 20)
# Softmax probabilities
expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
P = expZ / np.sum(expZ, axis=1, keepdims=True)  # (20, 20)

# Target probabilities for merged classes
T = np.zeros((20, K))
for c, (i1, i2) in enumerate(pairs):
    T[:, c] = P[:, i1] + P[:, i2]

# We will train new weights V (10,128) and bias c (10,) to minimize cross-entropy
# L = - sum_i sum_c T[i,c] log(softmax(V @ h_i + c)_c)
# This is a convex function.

def softmax(logits):
    # logits shape (N, K)
    max_log = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - max_log)
    return e / np.sum(e, axis=1, keepdims=True)

def loss_and_grad(params):
    V = params[:K*n_dim].reshape(K, n_dim)
    c = params[K*n_dim:]
    logits = H @ V.T + c  # (20, K)
    probs = softmax(logits)
    # cross-entropy: - sum_i sum_c T[i,c] log(probs[i,c])
    eps = 1e-12
    loss = -np.sum(T * np.log(probs + eps)) / 20
    # gradient
    diff = probs - T  # (20, K)
    # dL/dV = (1/20) * diff^T @ H  -> (K, n_dim)
    dV = (diff.T @ H) / 20
    # dL/dc = (1/20) * sum(diff, axis=0)
    dc = np.mean(diff, axis=0)
    return loss, np.concatenate([dV.flatten(), dc])

n_dim = 128
# Initial guess: use average weights and biases
V0 = np.zeros((K, n_dim))
c0 = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    V0[c] = (fc2_w[i1] + fc2_w[i2]) / 2.0
    c0[c] = (fc2_b[i1] + fc2_b[i2]) / 2.0

# We can also try sum weights
# V0_sum = V0 * 2.0
# c0_sum = c0 * 2.0

# Optimize with L-BFGS-B
init_params = np.concatenate([V0.flatten(), c0])
# Bounds: None
options = {'maxiter': 5000, 'ftol': 1e-12}
res = minimize(lambda p: loss_and_grad(p), init_params, method='L-BFGS-B', jac=True, options=options)
print("Distillation optimization success:", res.success)
print(res.message)
V_dist = res.x[:K*n_dim].reshape(K, n_dim)
c_dist = res.x[K*n_dim:]

# Evaluate on prototypes
logits_dist = H @ V_dist.T + c_dist
probs_dist = softmax(logits_dist)
pred_dist = np.argmax(logits_dist, axis=1)
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c
acc = np.mean(pred_dist == true_class)
print("Distilled accuracy on prototypes:", acc)
# Also check cross-entropy
ce = -np.mean(np.sum(T * np.log(probs_dist + 1e-12), axis=1))
print("Cross-entropy on prototypes:", ce)

# Save candidate
np.savez('/work/candidate_distill.npz', new_fc2_w=V_dist, new_fc2_b=c_dist)
print("Saved distilled candidate.")
