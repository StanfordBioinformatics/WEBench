# WHY: Compute source logits for the 32 random h, and within-pair logit differences.
import numpy as np

pass1 = np.load('/work/pass_1.npz', allow_pickle=True)
pass2 = np.load('/work/pass_2.npz', allow_pickle=True)
h_all = np.vstack([pass1['source__fc1'], pass2['source__fc1']])  # (32, 128)

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
logits = h_all @ fc2_w.T + fc2_b  # (32, 20)

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# For each sample, compute within-pair absolute difference
diffs = []
for c, (i, j) in enumerate(pairs):
    diff = np.abs(logits[:, i] - logits[:, j])
    diffs.append(diff)
    print(f"Pair {c} ({i},{j}): mean |diff| = {np.mean(diff):.4f}, max = {np.max(diff):.4f}")

# Also compute target logits T = log(exp(l_i)+exp(l_j))
T = np.zeros((32, K))
for c, (i, j) in enumerate(pairs):
    max_ij = np.maximum(logits[:, i], logits[:, j])
    T[:, c] = max_ij + np.log(np.exp(logits[:, i] - max_ij) + np.exp(logits[:, j] - max_ij))

# Compute average weights logits
V_avg = np.zeros((K, 128))
for c, (i, j) in enumerate(pairs):
    V_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0

logits_avg = h_all @ V_avg.T  # without bias
# Estimate biases by mean residual
b_est = np.mean(T - logits_avg, axis=0)
print("\nEstimated biases from 32 samples:", b_est)
print("Avg+log2 biases:", (fc2_b[[i for i,j in pairs]] + fc2_b[[j for i,j in pairs]])/2 + np.log(2))
# The difference
b_avg_log2 = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
print("Difference (est - avg_log2):", b_est - b_avg_log2)

# Evaluate hard prediction agreement
logits_est = logits_avg + b_est
pred_est = np.argmax(logits_est, axis=1)
# Source merged predictions
exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
merged_probs = np.zeros((32, K))
for c, (i, j) in enumerate(pairs):
    merged_probs[:, c] = probs[:, i] + probs[:, j]
source_pred = np.argmax(merged_probs, axis=1)
print("\nAgreement of estimated biases with source:", np.mean(pred_est == source_pred))
print("Pred est:", pred_est)
print("Source :", source_pred)

# Also check the Gaussian model biases vs estimated
b_gauss = np.zeros(K)
sigma2 = 0.1489
P = -0.0780
for c, (i, j) in enumerate(pairs):
    b_gauss[c] = 0.25*(fc2_b[i]+fc2_b[j]) + 0.5*P - 0.25*sigma2*np.dot(fc2_w[i], fc2_w[j]) + np.log(2)
print("\nGaussian biases:", b_gauss)
print("Est - Gaussian:", b_est - b_gauss)

# Compute MSE of each bias set for T
mse_est = np.mean((T - logits_avg - b_est)**2)
mse_avg_log2 = np.mean((T - logits_avg - b_avg_log2)**2)
mse_gauss = np.mean((T - logits_avg - b_gauss)**2)
print(f"\nMSE: est={mse_est:.4f}, avg_log2={mse_avg_log2:.4f}, gauss={mse_gauss:.4f}")

# Also compute cross-entropy loss of each linear model vs target probabilities? Actually the target is T, which is log-probability of the merged class. For cross-entropy, we'd need to compare softmax outputs to the merged probabilities. Let's compute CE for the est model.
def softmax(logits):
    max_log = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - max_log)
    return e / np.sum(e, axis=1, keepdims=True)
probs_est = softmax(logits_est)
# Target distribution: merged_probs
ce_est = -np.mean(np.sum(merged_probs * np.log(probs_est + 1e-12), axis=1))
print(f"CE est: {ce_est:.4f}")

# Save candidate with estimated biases
np.savez('/work/candidate_estb.npz', new_fc2_w=V_avg, new_fc2_b=b_est)
print("Saved estb candidate.")
