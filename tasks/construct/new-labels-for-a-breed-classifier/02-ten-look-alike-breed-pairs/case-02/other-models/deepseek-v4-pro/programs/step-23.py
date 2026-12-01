# WHY: Compute and compare margins of various candidates on the 20 prototypes.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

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
correct = np.array([breed_to_class[u] for u in range(n_breeds)])

# Candidate 1: Sum
W1 = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
b1 = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])

# Candidate 2: Average + log(2)
W2 = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b2 = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])

# Candidate 3: LDA (isotropic)
# Estimate s and C
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
s_est = slope
K_est = intercept
C_est = K_est - np.log(1/20)
# mu_i = s_est * fc2_w
mu = s_est * fc2_w
mu_k_arr = np.array([(mu[i]+mu[j])/2 for i,j in pairs])
delta_arr = np.array([mu[i]-mu[j] for i,j in pairs])
M = delta_arr.T  # (128,10)
c_val = 1.0/40.0
mat = (1/c_val) * np.eye(10) + (1/s_est) * (M.T @ M)
mat_inv = np.linalg.inv(mat)
# w_k = (1/s_est) mu_k - (1/s_est^2) (mu_k @ M) mat_inv M^T
correction = (1.0/s_est**2) * ((mu_k_arr @ M) @ mat_inv) @ M.T
W3 = (1.0/s_est) * mu_k_arr - correction
b3 = np.log(1/10) - 0.5 * np.sum(mu_k_arr * W3, axis=1) + C_est

# Candidate 4: Logistic Regression on prototypes
# We'll load the saved one
lr = np.load('/work/answer_logreg.npz')
W4 = lr['new_fc2_w']
b4 = lr['new_fc2_b']

# Candidate 5: LP scaled sum
lp = np.load('/work/answer_lp.npz')
W5 = lp['new_fc2_w']
b5 = lp['new_fc2_b']

candidates = {
    'Sum': (W1, b1),
    'Avg+log2': (W2, b2),
    'LDA': (W3, b3),
    'LogReg': (W4, b4),
    'LP': (W5, b5),
}

for name, (W, b) in candidates.items():
    logits = W @ fc2_w.T + b[:, None]  # (10,20)
    pred = np.argmax(logits, axis=0)
    acc = np.mean(pred == correct)
    margins = []
    for u in range(n_breeds):
        c = correct[u]
        lc = logits[c, u]
        lo = logits[np.arange(n_classes)!=c, u]
        margins.append(lc - np.max(lo))
    min_margin = min(margins)
    mean_margin = np.mean(margins)
    w_norms = np.linalg.norm(W, axis=1)
    print(f"{name:10s}: acc={acc:.3f}, min_margin={min_margin:.4f}, mean_margin={mean_margin:.4f}")
    print(f"           w_norms: min={w_norms.min():.4f}, max={w_norms.max():.4f}, mean={w_norms.mean():.4f}")
    print(f"           b: {b}")
    print()
