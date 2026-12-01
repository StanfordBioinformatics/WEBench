# WHY: Compute logits statistics for the average Gaussian candidate on random h from pass 2 and on prototypes.
import numpy as np

data = np.load('/work/pass_2.npz')
h_rand = data['source__fc1']

# Load or recompute average Gaussian candidate
fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# Gaussian parameters
sigma_opt = 0.1489
C_opt = -0.0780

new_w_avg = np.zeros((K, 128))
new_b_avg = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    w_avg = (fc2_w[i1] + fc2_w[i2]) / 2.0
    new_w_avg[c] = w_avg
    new_b_avg[c] = C_opt - 0.5 * sigma_opt * np.sum(w_avg**2)

# Logits on random h
logits_rand = h_rand @ new_w_avg.T + new_b_avg
print("Average Gaussian logits on random h:")
print("Mean:", logits_rand.mean(), "Std:", logits_rand.std())
print("Min:", logits_rand.min(), "Max:", logits_rand.max())
# Source original logits
logits_src = h_rand @ fc2_w.T + fc2_b
print("Source logits on random h: mean", logits_src.mean(), "min", logits_src.min(), "max", logits_src.max())

# Compare predictions
src_merged = np.zeros(16, dtype=int)
exp_src = np.exp(logits_src - np.max(logits_src, axis=1, keepdims=True))
probs_src = exp_src / np.sum(exp_src, axis=1, keepdims=True)
for c, (i1, i2) in enumerate(pairs):
    merged_probs = probs_src[:, i1] + probs_src[:, i2]
    # We need to compute the merged predictions for source properly.
    # Actually we did earlier: source merged predictions were computed from the sum of probabilities.
    # Let's recompute.
probs_merged = np.zeros((16, K))
for c, (i1, i2) in enumerate(pairs):
    probs_merged[:, c] = probs_src[:, i1] + probs_src[:, i2]
src_merged = np.argmax(probs_merged, axis=1)
pred_avg = np.argmax(logits_rand, axis=1)
print("Source merged predictions:", src_merged)
print("Average Gaussian predictions:", pred_avg)
print("Agreement:", np.mean(src_merged == pred_avg))

# Also compute logits on relu prototypes
H_relu = np.maximum(0, fc2_w)
logits_proto = H_relu @ new_w_avg.T + new_b_avg
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c
pred_proto = np.argmax(logits_proto, axis=1)
acc_proto = np.mean(pred_proto == true_class)
print("Average Gaussian accuracy on relu prototypes:", acc_proto)
# Show margins
for i in range(20):
    ci = true_class[i]
    correct = logits_proto[i, ci]
    others = np.delete(logits_proto[i], ci)
    margin = correct - np.max(others)
    print(f"  Proto {i}: margin {margin:.4f}")
