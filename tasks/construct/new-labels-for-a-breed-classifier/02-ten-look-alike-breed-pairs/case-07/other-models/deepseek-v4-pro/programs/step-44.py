# WHY: Generate synthetic h from the fitted generative model and evaluate candidates'
# expected accuracy under this model to select the best candidate.
import numpy as np
from scipy.special import softmax

# Load original weights and the fitted diagonal D and v from NNLS
fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
log_prior_20 = np.log(1/20)

# Recompute D and v using NNLS
from scipy.optimize import nnls
W2 = fc2_w**2
n = 20
P = np.eye(n) - np.ones((n,n))/n
A = P @ (-0.5 * W2)
target = P @ (fc2_b - log_prior_20)
d, _ = nnls(A, target)
v = np.mean(fc2_b - log_prior_20 + 0.5 * W2 @ d)
D = np.diag(d)  # 128x128

# Means for each breed k: mu_k = D @ w_k (which is d * w_k element-wise)
mu = fc2_w * d[np.newaxis, :]  # (20, 128)

# Covariance: D
# Sample h for each breed k: h = mu_k + D^(1/2) @ epsilon, epsilon ~ N(0,I)
# We'll sample N_per_class = 5000, total 100,000
np.random.seed(0)
N_per_class = 5000
total_samples = 20 * N_per_class
# Precompute sqrt(D)
sqrt_d = np.sqrt(d)
# Generate samples: for each class, sample epsilon and transform
# We can vectorize: choose classes randomly according to prior (equal)
class_ids = np.repeat(np.arange(20), N_per_class)
epsilon = np.random.randn(total_samples, 128)
# h = mu[class_ids] + epsilon * sqrt_d[np.newaxis, :] (broadcast)
h_samples = mu[class_ids] + epsilon * sqrt_d[np.newaxis, :]

# Compute original logits for these h: z = h @ fc2_w.T + fc2_b
z_samples = h_samples @ fc2_w.T + fc2_b  # (100000, 20)

# True new class labels: the union of the two breeds
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
# For each sample, the true class is the class of the breed it was generated from.
# class_ids gives the breed. Map breed to new class.
breed_to_new = {}
for c, (i,j) in enumerate(pairs):
    breed_to_new[i] = c
    breed_to_new[j] = c
y_true = np.array([breed_to_new[k] for k in class_ids])  # (100000,)

# Bayes optimal: the true new class probabilities are proportional to sum of softmax probabilities of the two breeds.
# Actually, the true posterior of new class C given h is p(C|h) = sum_{k in C} p(k|h).
# p(k|h) = softmax(z)_k. So we can compute p(C|h) and take argmax.
probs_20 = softmax(z_samples, axis=1)  # (100000, 20)
probs_10 = np.zeros((total_samples, 10))
for c, (i,j) in enumerate(pairs):
    probs_10[:, c] = probs_20[:, i] + probs_20[:, j]
bayes_pred = np.argmax(probs_10, axis=1)
bayes_acc = np.mean(bayes_pred == y_true)
print(f"Bayes optimal accuracy (under model): {bayes_acc:.4f}")

# Now evaluate candidates
candidates = {
    'simple': np.load('/work/answer.npz'),
    'lmmse': np.load('/work/answer_lmmse.npz'),
    'corrected': np.load('/work/answer_corrected.npz'),
    'h0': np.load('/work/answer_h0.npz'),
    'relu': np.load('/work/answer_relu.npz'),
    'quad': np.load('/work/answer_quad.npz'),
    'relevant': np.load('/work/answer_relevant.npz'),
    'nnls': np.load('/work/answer_nnls.npz'),
    'gmm': np.load('/work/answer_gmm.npz'),
}

for name, wb in candidates.items():
    w = wb['new_fc2_w']
    b = wb['new_fc2_b']
    logits = h_samples @ w.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == y_true)
    # Also compute the cross-entropy loss under the true probs_10
    # ce = -mean log softmax(w h + b)_true_class
    log_probs_pred = softmax(logits, axis=1)
    ce = -np.mean(np.log(log_probs_pred[np.arange(total_samples), y_true] + 1e-12))
    print(f"{name:12s}: Acc={acc:.4f}, CE={ce:.4f}")

# Also compute the accuracy of the source's 20-class classifier on this synthetic data
src_pred_20 = np.argmax(z_samples, axis=1)
src_acc_20 = np.mean(src_pred_20 == class_ids)
print(f"Source 20-class accuracy on synthetic data: {src_acc_20:.4f}")
