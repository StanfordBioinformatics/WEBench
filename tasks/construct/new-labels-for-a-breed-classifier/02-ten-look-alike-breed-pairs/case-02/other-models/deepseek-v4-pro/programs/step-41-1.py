# WHY: Evaluate various candidates on the synthetic Gaussian mixture model to estimate their expected accuracy and cross-entropy.
import numpy as np
from scipy.special import logsumexp, softmax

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

# Estimate s from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
sigma = np.sqrt(sigma2)
print("sigma2:", sigma2)

mu = sigma2 * fc2_w  # (20, 128)

# Generate synthetic test set from the Gaussian mixture
np.random.seed(9999)
N_test = 50000
# Sample breeds uniformly
breed_test = np.random.randint(0, n_breeds, size=N_test)
h_test = np.random.randn(N_test, dim) * sigma + mu[breed_test]

# Original logits
orig_logits = h_test @ fc2_w.T + fc2_b  # (N_test, 20)
# Ideal merged logits (logsumexp)
ideal_merged = np.zeros((N_test, n_classes))
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(orig_logits[:, [i, j]], axis=1)
ideal_labels = np.argmax(ideal_merged, axis=1)

print("Ideal label distribution:", np.bincount(ideal_labels, minlength=n_classes))

# Function to evaluate a candidate
def evaluate_candidate(W, b, name):
    logits = h_test @ W.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == ideal_labels)
    # Cross-entropy with ideal soft probabilities (using ideal_merged as logits)
    # Actually ideal_merged are logits; the softmax of ideal_merged gives the target probabilities.
    # Compute cross-entropy: -mean( log softmax(candidate_logits)[ideal_labels] )? But better: use the soft targets.
    # We'll compute the cross-entropy between candidate's softmax and the ideal merged softmax (as target distribution).
    # CE = -mean( sum_k target_k * log candidate_k )
    target_probs = softmax(ideal_merged, axis=1)
    candidate_log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    ce = -np.mean(np.sum(target_probs * candidate_log_probs, axis=1))
    print(f"  {name:12s}: acc={acc:.4f}, CE={ce:.6f}")
    return acc, ce

# Load candidates
candidates = {}

# Avg+log2
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
candidates['Avg+log2'] = (W_avg, b_avg)

# Sum
W_sum = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
b_sum = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])
candidates['Sum'] = (W_sum, b_sum)

# GenAvg
gen = np.load('/work/answer_genavg.npz')
candidates['GenAvg'] = (gen['new_fc2_w'], gen['new_fc2_b'])

# LDA
lda = np.load('/work/answer_lda.npz')
candidates['LDA'] = (lda['new_fc2_w'], lda['new_fc2_b'])

# LogReg (hard)
lr = np.load('/work/answer_logreg.npz')
candidates['LogReg'] = (lr['new_fc2_w'], lr['new_fc2_b'])

# OptApprox
opt = np.load('/work/answer_opt_approx.npz')
candidates['OptApprox'] = (opt['new_fc2_w'], opt['new_fc2_b'])

# FullOpt
full = np.load('/work/answer_fullopt.npz')
candidates['FullOpt'] = (full['new_fc2_w'], full['new_fc2_b'])

# AvgLP
avglp = np.load('/work/answer_avg_lp.npz')
candidates['AvgLP'] = (avglp['new_fc2_w'], avglp['new_fc2_b'])

# AvgOptB
aob = np.load('/work/answer_avg_optb.npz')
candidates['AvgOptB'] = (aob['new_fc2_w'], aob['new_fc2_b'])

# Synthetic LR (large weights) - we'll skip if too large
# syn = np.load('/work/answer_synthetic_lr.npz')
# candidates['SynLR'] = (syn['new_fc2_w'], syn['new_fc2_b'])

print("\nEvaluation on synthetic Gaussian mixture (N=50000):")
results = {}
for name, (W, b) in candidates.items():
    acc, ce = evaluate_candidate(W, b, name)
    results[name] = (acc, ce)

# Also evaluate the ideal logsumexp classifier's accuracy (it's 100% by definition on this data? Actually ideal_labels are from ideal_merged, so accuracy is 100%. But we can compute the cross-entropy of a perfect predictor? Not needed.)
