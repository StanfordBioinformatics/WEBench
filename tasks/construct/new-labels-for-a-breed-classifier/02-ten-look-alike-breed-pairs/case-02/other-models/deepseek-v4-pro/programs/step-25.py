# WHY: Construct a candidate based on the generative model: assume Sigma=I, mu_i = w_i, then merged class mean is (w_i+w_j)/2, and bias from the quadratic form.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
n_breeds = 20
dim = 128
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(n_breeds)])

# Estimate the constant C from original biases and weights under Sigma=I assumption
# b_i = -0.5 ||w_i||^2 + log(1/20) + C
# So C = b_i + 0.5 ||w_i||^2 - log(1/20)
norms_sq = np.sum(fc2_w**2, axis=1)
C_est = np.mean(fc2_b + 0.5 * norms_sq) - np.log(1/20)
print("Estimated C:", C_est)

# New weights: average of the two
W_new = np.array([(fc2_w[i] + fc2_w[j]) / 2.0 for i,j in pairs])
# New biases: -0.5 ||w_k||^2 + log(1/10) + C
b_new = -0.5 * np.sum(W_new**2, axis=1) + np.log(1/10) + C_est
print("b_new:", b_new)

# Evaluate on prototypes
logits = W_new @ fc2_w.T + b_new[:, None]
pred = np.argmax(logits, axis=0)
acc = np.mean(pred == correct)
margins = []
for u in range(n_breeds):
    c = correct[u]
    lc = logits[c, u]
    lo = logits[np.arange(10)!=c, u]
    margins.append(lc - np.max(lo))
print("Self-accuracy:", acc)
print("Min margin:", min(margins), "Mean margin:", np.mean(margins))
print("W norms:", np.linalg.norm(W_new, axis=1))

# Compare with Avg+log2 biases
b_avg_log2 = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
print("Avg+log2 biases:", b_avg_log2)
print("Difference:", b_new - b_avg_log2)

# Save this candidate
np.savez('/work/answer_genavg.npz', new_fc2_w=W_new.astype(np.float64), new_fc2_b=b_new.astype(np.float64))
print("Saved generative average candidate to /work/answer_genavg.npz")
