# WHY: Verify the gradient of the expected loss function using finite differences.
import numpy as np
from scipy.special import softmax, logsumexp

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']
n_breeds = 20
dim = 128
n_classes = 10

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
c_idx = np.array([breed_to_class[i] for i in range(n_breeds)])

norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
mu = sigma2 * fc2_w

# Random W and b
np.random.seed(0)
W_test = np.random.randn(n_classes, dim) * 0.1
b_test = np.random.randn(n_classes) * 0.1

# Analytical gradient function
def pack(W, b):
    return np.concatenate([W.ravel(), b])

def unpack(params):
    W = params[:n_classes*dim].reshape(n_classes, dim)
    b = params[n_classes*dim:]
    return W, b

def loss_and_grad(params):
    W, b = unpack(params)
    G = mu @ W.T + b
    P = softmax(G, axis=1)
    f = logsumexp(G, axis=1)
    
    term1 = - (np.sum(W[c_idx] * mu, axis=1) + b[c_idx])
    W_norms_sq = np.sum(W**2, axis=1)
    A = P @ W_norms_sq
    V = P @ W
    B = np.sum(V**2, axis=1)
    term2 = f + (sigma2 / 2.0) * (A - B)
    loss = np.mean(term1 + term2)
    
    grad_term1_W = np.zeros_like(W)
    for i in range(n_breeds):
        grad_term1_W[c_idx[i]] -= mu[i]
    grad_term1_W /= n_breeds
    grad_term1_b = -np.bincount(c_idx, minlength=n_classes) / n_breeds
    
    grad_f_W = np.zeros_like(W)
    for i in range(n_breeds):
        grad_f_W += np.outer(P[i], mu[i])
    grad_f_W /= n_breeds
    grad_f_b = np.mean(P, axis=0)
    
    grad_R_W_direct = np.zeros_like(W)
    grad_R_W_indirect = np.zeros_like(W)
    grad_R_b = np.zeros(n_classes)
    
    for i in range(n_breeds):
        Pi = P[i]
        Vi = V[i]
        for l in range(n_classes):
            grad_R_W_direct[l] += 2 * Pi[l] * (W[l] - Vi)
        q = W_norms_sq - 2 * (Vi @ W.T)
        q_bar = np.dot(Pi, q)
        dR_dG = Pi * (q - q_bar)
        grad_R_W_indirect += np.outer(dR_dG, mu[i])
        grad_R_b += dR_dG
    
    grad_R_W = (grad_R_W_direct + grad_R_W_indirect) / n_breeds
    grad_R_b /= n_breeds
    
    grad_W = grad_term1_W + grad_f_W + (sigma2 / 2.0) * grad_R_W
    grad_b = grad_term1_b + grad_f_b + (sigma2 / 2.0) * grad_R_b
    
    return loss, pack(grad_W, grad_b)

params_test = pack(W_test, b_test)
loss_val, grad_analytical = loss_and_grad(params_test)
print("Analytical loss:", loss_val)

# Numerical gradient
eps = 1e-5
grad_numerical = np.zeros_like(grad_analytical)
# Only check a subset due to time (1280+10 = 1290 parameters). We'll check a few random indices.
np.random.seed(1)
indices = np.random.choice(len(params_test), size=50, replace=False)
for idx in indices:
    params_plus = params_test.copy()
    params_plus[idx] += eps
    params_minus = params_test.copy()
    params_minus[idx] -= eps
    loss_plus, _ = loss_and_grad(params_plus)
    loss_minus, _ = loss_and_grad(params_minus)
    grad_numerical[idx] = (loss_plus - loss_minus) / (2 * eps)

# Compare
diff = np.abs(grad_analytical[indices] - grad_numerical[indices])
print("Max absolute diff on sampled:", np.max(diff))
print("Max relative diff:", np.max(diff / (np.abs(grad_numerical[indices]) + 1e-8)))
for i in range(min(10, len(indices))):
    idx = indices[i]
    print(f"  idx {idx}: analytical {grad_analytical[idx]:.6f}, numerical {grad_numerical[idx]:.6f}, diff {diff[i]:.6f}")
