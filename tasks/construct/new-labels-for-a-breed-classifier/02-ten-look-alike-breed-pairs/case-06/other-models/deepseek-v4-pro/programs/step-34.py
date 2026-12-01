# WHY: Collect all available h data and labels for training a merged classifier.
import numpy as np

# Load h from pass 1 and pass 2
pass1 = np.load('/work/pass_1.npz', allow_pickle=True)
pass2 = np.load('/work/pass_2.npz', allow_pickle=True)
h1 = pass1['source__fc1']  # (16, 128)
h2 = pass2['source__fc1']  # (16, 128)
h_rand = np.vstack([h1, h2])  # (32, 128)
print("Random h shape:", h_rand.shape)

# Compute source logits for these h
fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
logits_rand = h_rand @ fc2_w.T + fc2_b  # (32, 20)

# Compute merged probabilities and hard labels
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
true_class_merged = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class_merged[i] = c
    true_class_merged[j] = c

# Softmax
exp_logits = np.exp(logits_rand - np.max(logits_rand, axis=1, keepdims=True))
probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
merged_probs = np.zeros((32, K))
for c, (i, j) in enumerate(pairs):
    merged_probs[:, c] = probs[:, i] + probs[:, j]
hard_labels_rand = np.argmax(merged_probs, axis=1)
print("Hard labels distribution:", np.bincount(hard_labels_rand, minlength=K))

# Load QP prototypes (we computed them earlier but didn't save to disk; recompute quickly or load from previous block? They were in a variable but not saved. We'll recompute them.)
from scipy.optimize import minimize

def compute_qp_prototypes():
    n_breeds = 20
    n_dim = 128
    H_proto = np.zeros((n_breeds, n_dim))
    for i in range(n_breeds):
        h0 = np.maximum(0, fc2_w[i]) * 10.0
        cons = []
        for j in range(n_breeds):
            if j == i: continue
            def constraint(h, i=i, j=j):
                return np.dot(fc2_w[i] - fc2_w[j], h) + (fc2_b[i] - fc2_b[j]) - 1.0
            cons.append({'type': 'ineq', 'fun': constraint})
        bounds = [(0, None)] * n_dim
        res = minimize(lambda h: 0.5 * np.sum(h**2), h0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter': 5000, 'ftol': 1e-12})
        if res.success:
            H_proto[i] = res.x
        else:
            H_proto[i] = h0
    return H_proto

H_proto = compute_qp_prototypes()
print("QP prototypes shape:", H_proto.shape)
print("QP prototype norms:", np.linalg.norm(H_proto, axis=1))

# True labels for prototypes (merged)
y_proto = true_class_merged  # (20,)

# Combine datasets
X = np.vstack([H_proto, h_rand])
y = np.concatenate([y_proto, hard_labels_rand])
print("Combined X shape:", X.shape, "y shape:", y.shape)

# Save for later use
np.savez('/work/training_data.npz', X=X, y=y)
print("Saved training data.")
