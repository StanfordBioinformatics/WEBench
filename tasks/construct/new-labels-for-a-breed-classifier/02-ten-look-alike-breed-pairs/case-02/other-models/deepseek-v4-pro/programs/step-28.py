# WHY: Compute the ideal merged logits (log-sum-exp of original logits) on the 20 weight vectors and compare various candidates' logits.
import numpy as np
from scipy.special import logsumexp

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128
n_classes = 10

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(n_breeds)])

# Test points: the original weight vectors w_i (20 points)
X = fc2_w  # (20,128)

# Original logits
orig_logits = X @ fc2_w.T + fc2_b  # (20,20)

# Ideal merged logits: for each test point u, L_ideal_k = log(exp(orig_logits[u,i]) + exp(orig_logits[u,j]))
# We'll compute for all k
L_ideal = np.zeros((n_breeds, n_classes))
for k, (i,j) in enumerate(pairs):
    L_ideal[:, k] = logsumexp(orig_logits[:, [i, j]], axis=1)
# Note: these ideal logits are up to a common additive constant (logsumexp over all breeds).
# But for classification, only differences matter.
# We'll compute the "centered" ideal logits by subtracting the mean over classes for each test point.
L_ideal_centered = L_ideal - np.mean(L_ideal, axis=1, keepdims=True)

# Function to compute centered logits for a candidate
def centered_logits(W, b, X):
    logits = X @ W.T + b  # (N,10)
    return logits - np.mean(logits, axis=1, keepdims=True)

# Candidates
candidates = {}

# Sum
W_sum = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
b_sum = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])
candidates['Sum'] = (W_sum, b_sum)

# Avg+log2
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
candidates['Avg+log2'] = (W_avg, b_avg)

# LDA (my earlier)
lda = np.load('/work/answer_lda.npz')
candidates['LDA'] = (lda['new_fc2_w'], lda['new_fc2_b'])

# LogReg hard
logreg = np.load('/work/answer_logreg.npz')
candidates['LogReg'] = (logreg['new_fc2_w'], logreg['new_fc2_b'])

# GenAvg (generative average: weights = avg, bias = -0.5||w||^2 + log(1/10) + C)
gen = np.load('/work/answer_genavg.npz')
candidates['GenAvg'] = (gen['new_fc2_w'], gen['new_fc2_b'])

# LP scaled sum
lp = np.load('/work/answer_lp.npz')
candidates['LP'] = (lp['new_fc2_w'], lp['new_fc2_b'])

# Soft target logreg
soft = np.load('/work/answer_soft.npz')
candidates['Soft'] = (soft['new_fc2_w'], soft['new_fc2_b'])

# Evaluate each candidate: MSE between centered logits and ideal centered logits
print("MSE between candidate centered logits and ideal centered logits on the 20 prototypes (original w_i):")
for name, (W, b) in candidates.items():
    L_cand_centered = centered_logits(W, b, X)
    mse = np.mean((L_cand_centered - L_ideal_centered)**2)
    # Also correlation
    # Flatten
    corr = np.corrcoef(L_cand_centered.ravel(), L_ideal_centered.ravel())[0,1]
    # Hard accuracy of candidate on these points vs merged labels
    pred = np.argmax(X @ W.T + b, axis=1)
    acc = np.mean(pred == correct)
    print(f"  {name:10s}: MSE={mse:.6f}, corr={corr:.4f}, acc={acc:.3f}")

# Also evaluate on the means mu_i = s * w_i as test points
s_est = 0.023131  # from regression
mu = s_est * fc2_w
print("\nOn the estimated means mu_i = s * w_i:")
for name, (W, b) in candidates.items():
    L_cand_centered = centered_logits(W, b, mu)
    mse = np.mean((L_cand_centered - L_ideal_centered)**2)  # ideal logits still from w_i? We should recompute ideal logits using mu as h.
    # Recompute ideal logits with mu as input to the original classifier
    orig_logits_mu = mu @ fc2_w.T + fc2_b
    L_ideal_mu = np.zeros((n_breeds, n_classes))
    for k, (i,j) in enumerate(pairs):
        L_ideal_mu[:, k] = logsumexp(orig_logits_mu[:, [i, j]], axis=1)
    L_ideal_mu_centered = L_ideal_mu - np.mean(L_ideal_mu, axis=1, keepdims=True)
    L_cand_centered = centered_logits(W, b, mu)
    mse = np.mean((L_cand_centered - L_ideal_mu_centered)**2)
    corr = np.corrcoef(L_cand_centered.ravel(), L_ideal_mu_centered.ravel())[0,1]
    pred = np.argmax(mu @ W.T + b, axis=1)
    acc = np.mean(pred == correct)
    print(f"  {name:10s}: MSE={mse:.6f}, corr={corr:.4f}, acc={acc:.3f}")
