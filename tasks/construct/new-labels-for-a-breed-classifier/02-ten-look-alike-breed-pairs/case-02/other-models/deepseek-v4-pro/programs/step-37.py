# WHY: Implement the full expected loss minimization under the isotropic Gaussian mixture model, optimizing both W and b.
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128
n_classes = 10

# Pairs and breed->class mapping
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(n_breeds)])

# Estimate sigma^2 from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
print("sigma^2:", sigma2)

# Compute mu_i = sigma2 * fc2_w
mu = sigma2 * fc2_w  # (20, 128)

# Flatten parameters
def pack(W, b):
    return np.concatenate([W.ravel(), b])

def unpack(params):
    W = params[:n_classes*dim].reshape(n_classes, dim)
    b = params[n_classes*dim:]
    return W, b

# Compute approximate expected loss and gradient
def loss_and_grad(params):
    W, b = unpack(params)
    # G_i = W mu_i + b  (20, 10)
    G = mu @ W.T + b  # (20, 10)
    P = softmax(G, axis=1)  # (20, 10)
    f = logsumexp(G, axis=1)  # (20,)
    
    # A_i = sum_k P_{ik} ||W_k||^2
    W_norms_sq = np.sum(W**2, axis=1)  # (10,)
    A = P @ W_norms_sq  # (20,)
    # V_i = sum_k P_{ik} W_k  (20, 128)
    V = P @ W  # (20, 128)
    B = np.sum(V**2, axis=1)  # (20,)
    
    # Loss_i = - (W_{c_i}·mu_i + b_{c_i}) + f_i + (sigma2/2) (A_i - B_i)
    term1 = - (np.sum(W[correct] * mu, axis=1) + b[correct])  # (20,)
    term2 = f + (sigma2 / 2.0) * (A - B)
    loss = np.mean(term1 + term2)
    
    # Gradient w.r.t. W and b
    # d(term1)/dW: for each row k, contribution from samples where correct class is k: sum over i with c_i=k of -mu_i.
    # We can compute a matrix grad_term1_W of zeros (10,128), and add -mu_i to row correct[i] for each i.
    grad_term1_W = np.zeros_like(W)
    for i in range(n_breeds):
        grad_term1_W[correct[i]] -= mu[i]
    grad_term1_W /= n_breeds
    # d(term1)/db: for each k, - (number of i with c_i=k) / 20
    grad_term1_b = -np.bincount(correct, minlength=n_classes) / n_breeds
    
    # d(term2)/dW and db: term2 = f + (sigma2/2)(A - B)
    # First, gradient of f_i w.r.t. W and b:
    # d f_i / d W_{k,:} = P_{ik} mu_i, d f_i / d b = P_i
    grad_f_W = np.zeros_like(W)
    for i in range(n_breeds):
        # outer product: P_i (10,) and mu_i (128,)
        grad_f_W += np.outer(P[i], mu[i])
    grad_f_W /= n_breeds
    grad_f_b = np.mean(P, axis=0)
    
    # Gradient of R_i = A_i - B_i w.r.t. W and b
    # We need dR_i/dW and dR_i/db for each i, then average.
    # We'll compute per i and accumulate.
    grad_R_W = np.zeros_like(W)
    grad_R_b = np.zeros(n_classes)
    
    for i in range(n_breeds):
        Pi = P[i]  # (10,)
        Vi = V[i]  # (128,)
        # q_m = ||W_m||^2 - 2 Vi·W_m
        q = W_norms_sq - 2 * (Vi @ W.T)  # (10,)
        q_bar = np.dot(Pi, q)  # scalar
        # dR_i/dG_{i,k} = P_{ik} (q_k - q_bar)
        dR_dG = Pi * (q - q_bar)  # (10,)
        
        # Direct gradient w.r.t. W (treating P constant)
        # dR_i/dW_{l,:} = 2 P_{il} (W_l - V_i)
        # So we add this to grad_R_W, scaled by 1/n_breeds
        for l in range(n_classes):
            grad_R_W[l] += 2 * Pi[l] * (W[l] - Vi)
        
        # Indirect gradient via G: dR_i/dW += dR_dG (10,) outer mu_i (128,)
        grad_R_W += np.outer(dR_dG, mu[i])
        
        # Gradient w.r.t. b: dR_i/db = dR_dG
        grad_R_b += dR_dG
    
    grad_R_W /= n_breeds
    grad_R_b /= n_breeds
    
    # Total gradient of term2
    grad_term2_W = grad_f_W + (sigma2 / 2.0) * grad_R_W
    grad_term2_b = grad_f_b + (sigma2 / 2.0) * grad_R_b
    
    # Total gradient
    grad_W = grad_term1_W + grad_term2_W
    grad_b = grad_term1_b + grad_term2_b
    
    return loss, pack(grad_W, grad_b)

# Initial parameters: use OptApprox as starting point
opt_init = np.load('/work/answer_opt_approx.npz')
W_init = opt_init['new_fc2_w']
b_init = opt_init['new_fc2_b']
params_init = pack(W_init, b_init)

print("Initial loss:", loss_and_grad(params_init)[0])

# Optimize
def fun(params):
    loss, grad = loss_and_grad(params)
    return loss, grad

res = minimize(fun, params_init, jac=True, method='L-BFGS-B', options={'maxiter': 500, 'disp': False})
print("Optimization result:", res.success, res.message)
print("Final loss:", res.fun)
W_opt, b_opt = unpack(res.x)

# Save candidate
np.savez('/work/answer_fullopt.npz', new_fc2_w=W_opt.astype(np.float64), new_fc2_b=b_opt.astype(np.float64))
print("Saved full optimization candidate to /work/answer_fullopt.npz")

# Evaluate on 20 prototypes (original w_i as h) - just sanity
logits_test = W_opt @ fc2_w.T + b_opt[:, None]
pred_test = np.argmax(logits_test, axis=0)
acc_test = np.mean(pred_test == correct)
print("Self-accuracy on original w_i:", acc_test)

# Also evaluate on 16 random h from pass_1
data1 = np.load('/work/pass_1.npz')
h_random = data1['source__fc1']
ideal_merged = np.zeros((16, n_classes))
source_logits = data1['source__outputs']
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(source_logits[:, [i, j]], axis=1)
ideal_pred = np.argmax(ideal_merged, axis=1)
logits_random = h_random @ W_opt.T + b_opt
pred_random = np.argmax(logits_random, axis=1)
acc_random = np.mean(pred_random == ideal_pred)
print("Accuracy on 16 random h vs ideal merged:", acc_random)
print("Predictions:", pred_random)
print("Ideal:", ideal_pred)
