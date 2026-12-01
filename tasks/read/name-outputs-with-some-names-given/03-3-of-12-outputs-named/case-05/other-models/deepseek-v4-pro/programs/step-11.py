# WHY: Compute optimal g for each unit via gradient ascent to find directions that maximize each unit's logit.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']

def head_logits(g):
    # g shape (128,) or (N,128)
    s = g @ fc1_w.T + fc1_b  # (N,128)
    h = np.maximum(s, 0)
    return h @ fc2_w.T + fc2_b  # (N,12)

def unit_logit(g, u):
    return head_logits(g)[..., u]

# Gradient of unit u logit w.r.t g
def grad_unit_logit(g, u):
    s = g @ fc1_w.T + fc1_b  # (128,)
    h = np.maximum(s, 0)
    # derivative of ReLU
    relu_grad = (s > 0).astype(float)
    # d logit_u / d s_i = fc2_w[u, i] * relu_grad_i
    # d logit_u / d g = fc1_w^T @ (fc2_w[u] * relu_grad)
    grad = fc1_w.T @ (fc2_w[u] * relu_grad)
    return grad

# Gradient ascent with multiple random starts
num_starts = 50
learning_rate = 0.1
steps = 1000
optimal_g = np.zeros((12, 128))
optimal_logit = np.zeros(12)
np.random.seed(42)

for u in range(12):
    best_logit = -1e9
    best_g = None
    for start in range(num_starts):
        g = np.random.randn(128) * 0.5
        for t in range(steps):
            grad = grad_unit_logit(g, u)
            g += learning_rate * grad
            # optional: L2 regularization to keep g bounded? No need.
        logit = unit_logit(g, u)
        if logit > best_logit:
            best_logit = logit
            best_g = g.copy()
    optimal_g[u] = best_g
    optimal_logit[u] = best_logit
    print(f"Unit {u}: max logit {best_logit:.4f}")

print("Optimal logits per unit:", optimal_logit)

# Now compute M[u,v] = logit of unit v at optimal g of unit u
M = np.zeros((12,12))
for u in range(12):
    M[u,:] = head_logits(optimal_g[u])
print("\nLogit matrix M (row = optimal g for unit u, col = unit v):")
print(np.round(M, 3))

# Normalize rows to see relative preference
M_softmax = np.exp(M) / np.sum(np.exp(M), axis=1, keepdims=True)
print("\nSoftmax of M:")
print(np.round(M_softmax, 3))

# Cosine similarity of optimal g vectors
g_norm = np.linalg.norm(optimal_g, axis=1, keepdims=True)
g_normed = optimal_g / np.maximum(g_norm, 1e-10)
g_sim = g_normed @ g_normed.T
print("\nCosine similarity of optimal g vectors:")
print(np.round(g_sim, 3))
