# WHY: Inspect the FullOpt candidate's weights and biases, and evaluate on synthetic test again.
import numpy as np
from scipy.special import logsumexp, softmax

full = np.load('/work/answer_fullopt.npz')
W_full = full['new_fc2_w']
b_full = full['new_fc2_b']
print("W_full norms:", np.linalg.norm(W_full, axis=1))
print("b_full:", b_full)

# Compare with Avg+log2
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
print("W_avg norms:", np.linalg.norm(W_avg, axis=1))
print("b_avg:", b_avg)

# Synthetic test evaluation
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
sigma = np.sqrt(sigma2)
mu = sigma2 * fc2_w
np.random.seed(9999)
N_test = 50000
breed_test = np.random.randint(0, 20, size=N_test)
h_test = np.random.randn(N_test, 128) * sigma + mu[breed_test]
orig_logits = h_test @ fc2_w.T + fc2_b
ideal_merged = np.zeros((N_test, 10))
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(orig_logits[:, [i, j]], axis=1)
ideal_labels = np.argmax(ideal_merged, axis=1)

def evaluate(W, b, name):
    logits = h_test @ W.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == ideal_labels)
    print(f"{name}: acc={acc:.4f}")

evaluate(W_full, b_full, "FullOpt")
evaluate(W_avg, b_avg, "Avg+log2")
