# WHY: Evaluate various candidates on synthetic Gaussian mixture and compute expected loss, to select the best candidate.
import numpy as np
from scipy.special import logsumexp, softmax

fc2_w = W['fc2_w']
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

# Estimate sigma^2 from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
sigma = np.sqrt(sigma2)
print("sigma2:", sigma2)

mu = sigma2 * fc2_w  # (20, 128)

# Generate synthetic test set
np.random.seed(9999)
N_test = 50000
breed_test = np.random.randint(0, n_breeds, size=N_test)
h_test = np.random.randn(N_test, dim) * sigma + mu[breed_test]

# Original logits
orig_logits = h_test @ fc2_w.T + fc2_b
# Ideal merged logits
ideal_merged = np.zeros((N_test, n_classes))
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(orig_logits[:, [i, j]], axis=1)
ideal_labels = np.argmax(ideal_merged, axis=1)
print("Ideal label distribution:", np.bincount(ideal_labels, minlength=n_classes))

# Load candidates
candidates = {}

W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
candidates['Avg+log2'] = (W_avg, b_avg)

W_sum = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
b_sum = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])
candidates['Sum'] = (W_sum, b_sum)

gen = np.load('/work/answer_genavg.npz')
candidates['GenAvg'] = (gen['new_fc2_w'], gen['new_fc2_b'])

lda = np.load('/work/answer_lda.npz')
candidates['LDA'] = (lda['new_fc2_w'], lda['new_fc2_b'])

lr = np.load('/work/answer_logreg.npz')
candidates['LogReg'] = (lr['new_fc2_w'], lr['new_fc2_b'])

opt = np.load('/work/answer_opt_approx.npz')
candidates['OptApprox'] = (opt['new_fc2_w'], opt['new_fc2_b'])

full = np.load('/work/answer_fullopt.npz')
candidates['FullOpt'] = (full['new_fc2_w'], full['new_fc2_b'])

avglp = np.load('/work/answer_avg_lp.npz')
candidates['AvgLP'] = (avglp['new_fc2_w'], avglp['new_fc2_b'])

aob = np.load('/work/answer_avg_optb.npz')
candidates['AvgOptB'] = (aob['new_fc2_w'], aob['new_fc2_b'])

syn = np.load('/work/answer_synthetic_lr.npz')
candidates['SynLR'] = (syn['new_fc2_w'], syn['new_fc2_b'])

def evaluate_candidate(W, b, name):
    logits = h_test @ W.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == ideal_labels)
    target_probs = softmax(ideal_merged, axis=1)
    candidate_log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    ce = -np.mean(np.sum(target_probs * candidate_log_probs, axis=1))
    print(f"  {name:12s}: acc={acc:.4f}, CE={ce:.6f}")
    return acc, ce

print("\nEvaluation on synthetic Gaussian mixture (N=50000):")
for name, (W, b) in candidates.items():
    evaluate_candidate(W, b, name)

# Expected loss under Gaussian model (analytical)
def expected_loss(W, b):
    G = mu @ W.T + b
    P = softmax(G, axis=1)
    f = logsumexp(G, axis=1)
    term1 = - (np.sum(W[c_idx] * mu, axis=1) + b[c_idx])
    W_norms_sq = np.sum(W**2, axis=1)
    A = P @ W_norms_sq
    V = P @ W
    B = np.sum(V**2, axis=1)
    term2 = f + (sigma2/2) * (A - B)
    loss = np.mean(term1 + term2)
    return loss

print("\nExpected loss under Gaussian model:")
for name, (W, b) in candidates.items():
    loss = expected_loss(W, b)
    print(f"  {name:12s}: loss={loss:.6f}")
