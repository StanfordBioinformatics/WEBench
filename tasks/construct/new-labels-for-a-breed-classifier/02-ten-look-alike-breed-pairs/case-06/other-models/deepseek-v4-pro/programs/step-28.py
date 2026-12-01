# WHY: Compute the minimum-norm h0 that makes the original logits approximately zero-mean, and then construct the Taylor-approximation linear layer for merged classes.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # (20,128)
fc2_b = np.array(W['fc2_b'])  # (20,)

# Solve for h0 that minimizes ||fc2_w @ h + fc2_b||^2
# h0 = -pinv(fc2_w) @ fc2_b
pinv = np.linalg.pinv(fc2_w)  # (128,20)
h0 = -pinv @ fc2_b
print("h0 computed, norm:", np.linalg.norm(h0))
print("h0 min, max:", h0.min(), h0.max())

# Evaluate original logits at h0
l0 = fc2_w @ h0 + fc2_b
print("Logits at h0:", l0)
print("Mean logit at h0:", np.mean(l0), "Std:", np.std(l0))

# For each pair, compute softmax weights and bias
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

new_w_taylor = np.zeros((K, 128))
new_b_taylor = np.zeros(K)

for c, (i, j) in enumerate(pairs):
    li = l0[i]
    lj = l0[j]
    # softmax for the two logits
    max_l = max(li, lj)
    exp_i = np.exp(li - max_l)
    exp_j = np.exp(lj - max_l)
    sum_exp = exp_i + exp_j
    p_i = exp_i / sum_exp
    p_j = exp_j / sum_exp
    # weight
    new_w_taylor[c] = p_i * fc2_w[i] + p_j * fc2_w[j]
    # bias: log-sum-exp at h0 - W_C·h0
    log_sum_exp = max_l + np.log(sum_exp)
    new_b_taylor[c] = log_sum_exp - np.dot(new_w_taylor[c], h0)
    
print("\nTaylor weights and biases computed.")
# Check the logits at h0 for the new layer
new_logits_h0 = new_w_taylor @ h0 + new_b_taylor
print("New logits at h0:", new_logits_h0)
# Should equal log_sum_exp for each pair? Actually, by construction, new_logits_h0[c] = log_sum_exp(c) exactly? Let's verify:
for c, (i, j) in enumerate(pairs):
    expected = np.log(np.exp(l0[i]) + np.exp(l0[j]))
    print(f"Class {c}: expected {expected:.4f}, got {new_logits_h0[c]:.4f}")

# Evaluate on random h from pass_2
data = np.load('/work/pass_2.npz')
h_rand = data['source__fc1']
logits_taylor = h_rand @ new_w_taylor.T + new_b_taylor
pred_taylor = np.argmax(logits_taylor, axis=1)
print("Taylor predictions on random h:", pred_taylor)

# Source merged predictions
logits_src = h_rand @ fc2_w.T + fc2_b
exp_src = np.exp(logits_src - np.max(logits_src, axis=1, keepdims=True))
probs_src = exp_src / np.sum(exp_src, axis=1, keepdims=True)
probs_merged = np.zeros((16, K))
for c, (i, j) in enumerate(pairs):
    probs_merged[:, c] = probs_src[:, i] + probs_src[:, j]
src_merged = np.argmax(probs_merged, axis=1)
print("Source merged predictions:", src_merged)
print("Agreement:", np.mean(pred_taylor == src_merged))

# Also compute the average + log2 rule for comparison
new_w_avg = np.zeros((K, 128))
new_b_avg_log2 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_w_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b_avg_log2[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)
logits_avg_log2 = h_rand @ new_w_avg.T + new_b_avg_log2
pred_avg_log2 = np.argmax(logits_avg_log2, axis=1)
print("Avg+log2 predictions:", pred_avg_log2)
print("Agreement with source:", np.mean(pred_avg_log2 == src_merged))

# Save Taylor candidate
np.savez('/work/candidate_taylor.npz', new_fc2_w=new_w_taylor, new_fc2_b=new_b_taylor)
print("Saved Taylor candidate.")
