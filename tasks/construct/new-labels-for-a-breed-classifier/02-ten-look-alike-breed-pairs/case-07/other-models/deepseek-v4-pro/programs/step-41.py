# WHY: Construct a new candidate using the diagonal Sigma estimated via NNLS,
# and evaluate it against LSE on the pass 3 data.
import numpy as np

# Load the NNLS parameters from the previous fit (we'll recompute to be safe)
fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
log_prior_20 = np.log(1/20)
log_prior_10 = np.log(1/10)

# NNLS fit for diagonal Sigma
from scipy.optimize import nnls
W2 = fc2_w**2
n = 20
P = np.eye(n) - np.ones((n,n))/n
A = P @ (-0.5 * W2)
target = P @ (fc2_b - log_prior_20)
d, _ = nnls(A, target)
v = np.mean(fc2_b - log_prior_20 + 0.5 * W2 @ d)
print("v:", v)
print("d nonzeros:", np.count_nonzero(d))

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

new_w = np.zeros((10,128))
new_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    w_C = (fc2_w[i] + fc2_w[j]) / 2.0
    b_C = -0.5 * np.sum(d * w_C**2) + log_prior_10 + v
    new_w[idx] = w_C
    new_b[idx] = b_C
    # Also print the difference from simple average
    simple_b = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
    print(f"Class {idx}: w_C norm={np.linalg.norm(w_C):.4f}, b_C={b_C:.4f}, simple_b={simple_b:.4f}, diff={b_C - simple_b:.4f}")

# Save this candidate
np.savez('/work/answer_nnls.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_nnls.npz")

# Evaluate on pass 3 data
data = np.load('/work/pass_3.npz')
h = data['source__fc1']  # (16,128)
src_out = data['source__outputs']

# Compute LSE logits and predictions
lse_logits = np.zeros((16,10))
for k in range(16):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse_logits[k,c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))
lse_pred = np.argmax(lse_logits, axis=1)

# Evaluate NNLS candidate
logits_nnls = h @ new_w.T + new_b
nnls_pred = np.argmax(logits_nnls, axis=1)
acc = np.mean(nnls_pred == lse_pred)
print(f"NNLS candidate accuracy vs LSE: {acc:.4f}")

# Also compare with simple
simple_w = np.zeros((10,128))
simple_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    simple_w[idx] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[idx] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
logits_simple = h @ simple_w.T + simple_b
simple_pred = np.argmax(logits_simple, axis=1)
print(f"Simple candidate accuracy vs LSE: {np.mean(simple_pred == lse_pred):.4f}")
