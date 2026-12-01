# WHY: Evaluate the sum rule on the random h from pass_2 against the source's merged decision.
import numpy as np

data = np.load('/work/pass_2.npz')
h = data['source__fc1']  # (16, 128)

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

# Source logits
logits = h @ fc2_w.T + fc2_b  # (16, 20)
# Softmax
exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

# Merged classes
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
merged_probs = np.zeros((16, K))
for c, (i1, i2) in enumerate(pairs):
    merged_probs[:, c] = probs[:, i1] + probs[:, i2]
source_merged_pred = np.argmax(merged_probs, axis=1)
print("Source merged predictions:", source_merged_pred)

# Sum rule
new_w_sum = np.zeros((K, 128))
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_w_sum[c] = fc2_w[i1] + fc2_w[i2]
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]

sum_logits = h @ new_w_sum.T + new_b_sum
sum_pred = np.argmax(sum_logits, axis=1)
print("Sum rule predictions:", sum_pred)
print("Agreement:", np.mean(source_merged_pred == sum_pred))

# Also check the average rule with Gaussian bias
new_w_avg = new_w_sum / 2.0
# Compute Gaussian biases using sigma from earlier
sigma_opt = 0.1489
C_opt = -0.0780
new_b_avg_gauss = np.zeros(K)
for c in range(K):
    new_b_avg_gauss[c] = C_opt - 0.5 * sigma_opt * np.sum(new_w_avg[c]**2)

avg_gauss_logits = h @ new_w_avg.T + new_b_avg_gauss
avg_gauss_pred = np.argmax(avg_gauss_logits, axis=1)
print("Avg Gauss predictions:", avg_gauss_pred)
print("Agreement with source:", np.mean(source_merged_pred == avg_gauss_pred))

# Also check the SVM candidate
svm = np.load('/work/candidate_svm.npz')
svm_w = svm['new_fc2_w']
svm_b = svm['new_fc2_b']
svm_logits = h @ svm_w.T + svm_b
svm_pred = np.argmax(svm_logits, axis=1)
print("SVM predictions:", svm_pred)
print("Agreement with source:", np.mean(source_merged_pred == svm_pred))

# Ridge candidate
ridge = np.load('/work/candidate_ridge.npz')
ridge_w = ridge['new_fc2_w']
ridge_b = ridge['new_fc2_b']
ridge_logits = h @ ridge_w.T + ridge_b
ridge_pred = np.argmax(ridge_logits, axis=1)
print("Ridge predictions:", ridge_pred)
print("Agreement with source:", np.mean(source_merged_pred == ridge_pred))

# Sum with optimized biases
sum_optb = np.load('/work/candidate_sum_optb.npz')
sum_optb_w = sum_optb['new_fc2_w']
sum_optb_b = sum_optb['new_fc2_b']
sum_optb_logits = h @ sum_optb_w.T + sum_optb_b
sum_optb_pred = np.argmax(sum_optb_logits, axis=1)
print("Sum optb predictions:", sum_optb_pred)
print("Agreement with source:", np.mean(source_merged_pred == sum_optb_pred))
