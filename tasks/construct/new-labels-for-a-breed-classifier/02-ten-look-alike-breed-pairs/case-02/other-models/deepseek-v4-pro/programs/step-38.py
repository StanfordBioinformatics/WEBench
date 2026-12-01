# WHY: Generate synthetic feature vectors from the Gaussian mixture model implied by the original weights, and train a logistic regression to approximate the ideal merged classifier.
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128
n_classes = 10

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]

# Estimate sigma^2 from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
sigma = np.sqrt(sigma2)
print(f"sigma2: {sigma2:.6f}, sigma: {sigma:.6f}")

# Generate synthetic data
np.random.seed(1234)
N = 20000  # number of samples
breed_idx = np.random.randint(0, n_breeds, size=N)  # uniform prior

# Sample h from N(mu_i, sigma2 I), where mu_i = sigma2 * fc2_w[i]
mu_all = sigma2 * fc2_w  # (20, 128)
h_synthetic = np.random.randn(N, dim) * sigma + mu_all[breed_idx]  # (N, 128)

# Compute original 20 logits for each synthetic h
original_logits = h_synthetic @ fc2_w.T + fc2_b  # (N, 20)

# Compute ideal merged logits and hard labels
ideal_merged_logits = np.zeros((N, n_classes))
for k, (i, j) in enumerate(pairs):
    ideal_merged_logits[:, k] = logsumexp(original_logits[:, [i, j]], axis=1)
ideal_labels = np.argmax(ideal_merged_logits, axis=1)

# Check class distribution
print("Ideal label distribution:", np.bincount(ideal_labels, minlength=n_classes))

# Now train a multinomial logistic regression on this synthetic data.
# We'll use L-BFGS on the cross-entropy loss with L2 regularization.

# Flatten parameters
def pack(W, b):
    return np.concatenate([W.ravel(), b])

def unpack(params):
    W = params[:n_classes*dim].reshape(n_classes, dim)
    b = params[n_classes*dim:]
    return W, b

# Regularization parameter (we'll use small L2 to avoid overfitting, but with 20k samples it should be fine)
lam = 1e-4

def loss(params):
    W, b = unpack(params)
    logits = h_synthetic @ W.T + b  # (N, 10)
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    # Cross-entropy
    ce = -np.mean(log_probs[np.arange(N), ideal_labels])
    # L2 reg
    reg = 0.5 * lam * np.sum(W**2)
    return ce + reg

def grad(params):
    W, b = unpack(params)
    logits = h_synthetic @ W.T + b
    probs = softmax(logits, axis=1)  # (N, 10)
    # Create one-hot for ideal labels
    Y = np.zeros((N, n_classes))
    Y[np.arange(N), ideal_labels] = 1
    diff = probs - Y  # (N, 10)
    dW = (h_synthetic.T @ diff).T / N  # (10, 128)
    db = np.mean(diff, axis=0)  # (10,)
    dW_reg = lam * W
    return pack(dW + dW_reg, db)

# Initial parameters: use Avg+log2 as start
W_init = np.array([(fc2_w[i] + fc2_w[j]) / 2.0 for i,j in pairs])
b_init = np.array([(fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2) for i,j in pairs])

params_init = pack(W_init, b_init)
print("Initial loss:", loss(params_init))

# Optimize
# We'll use a subset for faster convergence? Actually 20k * 128 is fine.
res = minimize(loss, params_init, jac=grad, method='L-BFGS-B', options={'maxiter': 500})
print("Optimization result:", res.success, res.message)
print("Final loss:", res.fun)
W_opt, b_opt = unpack(res.x)

# Save candidate
np.savez('/work/answer_synthetic_lr.npz', new_fc2_w=W_opt.astype(np.float64), new_fc2_b=b_opt.astype(np.float64))
print("Saved synthetic LR candidate to /work/answer_synthetic_lr.npz")

# Evaluate on the 20 prototypes (original w_i as h) - sanity
correct_proto = np.array([ [c for c,(i,j) in enumerate(pairs) for _ in (0,1)][u] for u in range(20)])  # breed_to_class
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct_proto = np.array([breed_to_class[u] for u in range(20)])
logits_proto = W_opt @ fc2_w.T + b_opt[:, None]
pred_proto = np.argmax(logits_proto, axis=0)
acc_proto = np.mean(pred_proto == correct_proto)
print("Self-accuracy on prototypes:", acc_proto)

# Evaluate on the 16 random h from pass_1
data1 = np.load('/work/pass_1.npz')
h_rand = data1['source__fc1']
source_logits_rand = data1['source__outputs']
ideal_merged_rand = np.zeros((16, n_classes))
for k, (i,j) in enumerate(pairs):
    ideal_merged_rand[:, k] = logsumexp(source_logits_rand[:, [i, j]], axis=1)
ideal_pred_rand = np.argmax(ideal_merged_rand, axis=1)
logits_rand = h_rand @ W_opt.T + b_opt
pred_rand = np.argmax(logits_rand, axis=1)
acc_rand = np.mean(pred_rand == ideal_pred_rand)
print("Accuracy on 16 random h vs ideal:", acc_rand)
print("Predictions:", pred_rand)
print("Ideal:", ideal_pred_rand)

# Compare weights with Avg+log2
print("Norm of difference from Avg+log2 weights:", np.linalg.norm(W_opt - W_init))
print("Bias difference:", b_opt - b_init)
