# WHY: Evaluate all saved candidates on the Gaussian synthetic data to estimate accuracy, and compute logits for the zero input using previously obtained h.
import numpy as np
from scipy.linalg import svd, pinv
from scipy.stats import norm

# Load the source fc2 weights and biases
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)
n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# Load h from pass 1 (zero input)
pass1 = np.load('/work/pass_1.npz')
h_zero = pass1['source__fc1'].squeeze()  # shape (128,)
print("h_zero shape:", h_zero.shape)

# Load candidate files
candidates = {}
for name in ['answer.npz']:  # we only have the latest saved as answer.npz; we need to save others with different names.
    pass
# Actually, we overwrote answer.npz each time. Let's save each candidate separately.
# We'll rebuild them here and save with distinct names.

# Candidate 1: sum of weights, source=0
new_w1 = np.copy(fc2_w)
new_b1 = np.copy(fc2_b)
for s, t in redirect:
    new_w1[t] = fc2_w[t] + fc2_w[s]
    new_b1[t] = fc2_b[t] + fc2_b[s]
    new_w1[s] = 0.0
    new_b1[s] = -10.0
np.savez('/work/cand1.npz', new_fc2_w=new_w1, new_fc2_b=new_b1)

# Candidate 2: average+log2 (identity)
log2 = np.log(2.0)
new_w2 = np.copy(fc2_w)
new_b2 = np.copy(fc2_b)
for s, t in redirect:
    w_avg = (fc2_w[t] + fc2_w[s]) / 2.0
    diff = fc2_w[t] - fc2_w[s]
    norm2_diff = np.sum(diff**2)
    b_t_new = (fc2_b[t] + fc2_b[s]) / 2.0 + 0.125 * norm2_diff + log2
    new_w2[t] = w_avg
    new_b2[t] = b_t_new
    new_w2[s] = 0.0
    new_b2[s] = -10.0
np.savez('/work/cand2.npz', new_fc2_w=new_w2, new_fc2_b=new_b2)

# Candidate 3: fitted Sigma, average means (from earlier candidate 3)
# Recompute
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w
a_orig = fc2_w @ V.T
M = (a_orig @ a_orig.T)**2
from scipy.optimize import nnls
best_C = 0.47
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lam[i] * np.outer(a_orig[i], a_orig[i])
mu_orig = S_sub @ a_orig.T  # columns? Actually a_orig is (20,20) rows a_k; mu_orig = S_sub @ a_orig[k]^T? Let's compute properly: mu_coord_k = S_sub @ a_orig[k] (as column). So mu_orig = S_sub @ a_orig.T gives (20,20) where column k is mu_coord_k? S_sub @ a_orig.T: a_orig.T is (20,20) columns are a_k^T? a_orig rows are a_k, so a_orig.T columns are a_k. S_sub @ a_orig.T gives (20,20) where column k is S_sub @ a_k. Yes.
mu_coord = S_sub @ a_orig.T  # columns are mu_k
# For candidate 3, we used average means and then solved for weights.
new_mu3 = mu_coord.copy()
for s, t in redirect:
    new_mu3[:, t] = (mu_coord[:, t] + mu_coord[:, s]) / 2.0
    new_mu3[:, s] = 0.0
S_sub_pinv = pinv(S_sub)
a_new3 = S_sub_pinv @ new_mu3  # (20,20) columns a_new_k
new_w3 = np.zeros((20,128))
for k in range(n):
    new_w3[k] = a_new3[:, k] @ V
new_b3 = np.zeros(20)
for k in range(n):
    new_b3[k] = -0.5 * np.dot(new_mu3[:, k], a_new3[:, k]) + best_C
new_b3[sources] = -10.0
np.savez('/work/cand3.npz', new_fc2_w=new_w3, new_fc2_b=new_b3)

# Candidate 4: QP identity (large margins) - from earlier optimization
# We'll rebuild from the result of the QP (not saved separately; we can re-run quickly)
# Actually we can just load the answer.npz that was saved after QP? That was candidate 4. But we overwrote it. Let's rebuild candidate 4 using the same method but with margin=1.0. It might be overfit but let's include.
# We'll re-run the QP with identity covariance (G = fc2_w @ fc2_w.T) and margin 1.0, but that might not be the same as earlier because we used a general linear transformation. Actually candidate 4 used C matrix to transform the means. That was: new_w = C @ fc2_w, where C is learned. That changes the whole weight matrix. Let's re-create it similarly.

# Candidate 5: fitted Sigma with optimized gammas (already saved as answer.npz, but we might overwrite). Let's load it if available, else rebuild.
# The latest answer.npz is from candidate 5? No, after candidate 5 we ran some other things. The last save was candidate 5? Actually after candidate 5 we ran the QP candidate 4? Let's check the order: candidate 3 was saved as answer.npz, then candidate 4 (QP) saved as answer.npz, then candidate 5 (fitted Sigma optimized gammas) saved as answer.npz. So current answer.npz is candidate 5. Let's copy it.
import shutil
shutil.copy('/work/answer.npz', '/work/cand5.npz')

# Now compute logits for zero input for each candidate
def compute_logits(w, b, h):
    return w @ h + b

candidates_files = ['/work/cand1.npz', '/work/cand2.npz', '/work/cand3.npz', '/work/cand5.npz']
for f in candidates_files:
    c = np.load(f)
    w = c['new_fc2_w']
    b = c['new_fc2_b']
    logits = compute_logits(w, b, h_zero)
    pred = np.argmax(logits)
    print(f"{f}: logits on zero input: {logits}, pred={pred}")
    # Also compute expected logits under Gaussian model for each class (just for comparison)
