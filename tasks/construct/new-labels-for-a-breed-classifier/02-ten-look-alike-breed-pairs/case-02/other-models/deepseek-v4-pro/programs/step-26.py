# WHY: Train a 10-class logistic regression on the 20 weight vectors using soft targets derived from the original model's merged probabilities.
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128
n_classes = 10

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c

# Input features: the 20 weight vectors
X = fc2_w  # (20, 128)

# Original logits for each weight vector
original_logits = X @ fc2_w.T + fc2_b  # (20, 20)
# Softmax over 20 classes
orig_probs = softmax(original_logits, axis=1)  # (20, 20)

# Target probabilities for 10 classes: sum the two probs for each merged class
target_probs = np.zeros((n_breeds, n_classes))
for c in range(n_classes):
    i, j = pairs[c]
    target_probs[:, c] = orig_probs[:, i] + orig_probs[:, j]
# Ensure they sum to 1
assert np.allclose(target_probs.sum(axis=1), 1.0)

# We'll fit a multinomial logistic regression model to match these target probabilities.
# Parameters: W (10, 128), b (10,)
def pack(W, b):
    return np.concatenate([W.ravel(), b])

def unpack(params):
    W = params[:n_classes*dim].reshape(n_classes, dim)
    b = params[n_classes*dim:]
    return W, b

# Regularization
lam = 0.01  # small L2 reg

def loss(params):
    W, b = unpack(params)
    logits = X @ W.T + b  # (20, 10)
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    # Cross-entropy with soft targets
    ce = -np.mean(np.sum(target_probs * log_probs, axis=1))
    # L2 reg
    reg = 0.5 * lam * np.sum(W**2)
    return ce + reg

def grad(params):
    W, b = unpack(params)
    logits = X @ W.T + b
    pred_probs = softmax(logits, axis=1)  # (20, 10)
    diff = pred_probs - target_probs  # (20, 10)
    dW = (X.T @ diff).T / n_breeds  # (10, 128)
    db = np.mean(diff, axis=0)  # (10,)
    dW_reg = lam * W
    return pack(dW + dW_reg, db)

# Initialization: use the weighted average candidate
exp_b = np.exp(fc2_b)
W_init = np.array([ (exp_b[i]*fc2_w[i] + exp_b[j]*fc2_w[j]) / (exp_b[i]+exp_b[j]) for i,j in pairs])
b_init = np.array([ np.log(exp_b[i]+exp_b[j]) for i,j in pairs])

params_init = pack(W_init, b_init)
print("Initial loss:", loss(params_init))

res = minimize(loss, params_init, jac=grad, method='L-BFGS-B', options={'maxiter': 1000})
print("Optimization result:", res.success, res.message)
print("Final loss:", res.fun)
W_opt, b_opt = unpack(res.x)

# Evaluate on the 20 training points: hard prediction accuracy vs merged hard labels
logits_train = X @ W_opt.T + b_opt
pred_train = np.argmax(logits_train, axis=1)
hard_labels = np.array([breed_to_class[u] for u in range(n_breeds)])
acc_train = np.mean(pred_train == hard_labels)
print("Training hard accuracy:", acc_train)
print("Predictions:", pred_train)
print("Hard labels:", hard_labels)

# Margins on training points
margins = []
for u in range(n_breeds):
    c = hard_labels[u]
    lc = logits_train[u, c]
    lo = logits_train[u, np.arange(n_classes)!=c]
    margins.append(lc - np.max(lo))
print("Min margin:", min(margins), "Mean margin:", np.mean(margins))
print("W norms:", np.linalg.norm(W_opt, axis=1))
print("b:", b_opt)

# Save candidate
np.savez('/work/answer_soft.npz', new_fc2_w=W_opt.astype(np.float64), new_fc2_b=b_opt.astype(np.float64))
print("Saved soft-target logistic regression candidate to /work/answer_soft.npz")
