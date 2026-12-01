# WHY: Train a 10-class logistic regression on the 20 weight vectors as data points (using only the weights).
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128
n_classes = 10

# Merged class labels for breeds 0..19
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
labels = np.array([breed_to_class[i] for i in range(n_breeds)])

# Data matrix X: the 20 weight vectors (as h)
X = fc2_w  # (20, 128)

# We'll fit a multinomial logistic regression model.
# Parameters: W (10, 128), b (10,)
# Loss = -1/20 Σ_i log softmax(W x_i + b)_{y_i} + λ/2 ||W||^2
# We'll optimize over W and b.

# Flatten parameters for optimizer
def pack(W, b):
    return np.concatenate([W.ravel(), b])

def unpack(params):
    W = params[:n_classes*dim].reshape(n_classes, dim)
    b = params[n_classes*dim:]
    return W, b

# Regularization
lam = 0.1

def loss(params):
    W, b = unpack(params)
    logits = X @ W.T + b  # (20, 10)
    # log softmax
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    # cross-entropy
    ce = -np.mean(log_probs[np.arange(n_breeds), labels])
    # L2 reg
    reg = 0.5 * lam * np.sum(W**2)
    return ce + reg

def grad(params):
    W, b = unpack(params)
    logits = X @ W.T + b
    probs = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))  # (20, 10)
    # Gradient for cross-entropy
    # For each sample, gradient wrt W: (probs - one_hot) * x
    # But more efficiently:
    # dL/dW = 1/N * X.T @ (probs - Y_onehot)  but we need to be careful with shapes.
    # Actually, dL/dW_{k,:} = 1/N Σ_i (p_{i,k} - y_{i,k}) X_i
    # Let's compute:
    Y_onehot = np.zeros((n_breeds, n_classes))
    Y_onehot[np.arange(n_breeds), labels] = 1
    diff = probs - Y_onehot  # (20, 10)
    dW = (X.T @ diff).T / n_breeds  # (10, 128)
    db = np.mean(diff, axis=0)  # (10,)
    # Add L2 reg gradient
    dW_reg = lam * W
    return pack(dW + dW_reg, db)

# Initialization: use sum of weights and biases from sum candidate
W_init = np.array([fc2_w[i] + fc2_w[j] for i,j in pairs])  # (10, 128)
b_init = np.array([fc2_b[i] + fc2_b[j] for i,j in pairs])
params_init = pack(W_init, b_init)

print("Initial loss:", loss(params_init))

# Optimize
res = minimize(loss, params_init, jac=grad, method='L-BFGS-B', options={'maxiter': 1000, 'disp': False})
print("Optimization result:", res.success, res.message)
print("Final loss:", res.fun)
W_opt, b_opt = unpack(res.x)

# Evaluate on the 20 training points
logits_train = X @ W_opt.T + b_opt
pred_train = np.argmax(logits_train, axis=1)
acc_train = np.mean(pred_train == labels)
print("Training accuracy:", acc_train)
print("Predictions:", pred_train)
print("True:", labels)

# Save candidate
np.savez('/work/answer_logreg.npz', new_fc2_w=W_opt.astype(np.float64), new_fc2_b=b_opt.astype(np.float64))
print("Saved logistic regression candidate to /work/answer_logreg.npz")

# Also compute margins
margins = []
for i in range(n_breeds):
    c = labels[i]
    lc = logits_train[i, c]
    lo = logits_train[i, np.arange(n_classes)!=c]
    margins.append(lc - np.max(lo))
print("Min margin:", min(margins), "Mean margin:", np.mean(margins))
print("W norms:", np.linalg.norm(W_opt, axis=1))
print("b:", b_opt)
