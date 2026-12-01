# WHY: Compute source and average logits for the zero-input h0.
import numpy as np

data = np.load('/work/pass_3.npz', allow_pickle=True)
h0 = data['source__fc1'][0]  # (128,)
fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

logits_src = h0 @ fc2_w.T + fc2_b
print("Source logits:", logits_src)
print("Source predicted breed:", np.argmax(logits_src))

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
V_avg = np.zeros((K, 128))
b_avg = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    V_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    b_avg[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

logits_avg = h0 @ V_avg.T + b_avg
print("Average logits:", logits_avg)
print("Average predicted class:", np.argmax(logits_avg))

# Also compute the source merged probabilities
exp_src = np.exp(logits_src - np.max(logits_src))
probs_src = exp_src / np.sum(exp_src)
merged_probs = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    merged_probs[c] = probs_src[i] + probs_src[j]
print("Source merged probs:", merged_probs)
print("Source merged pred:", np.argmax(merged_probs))
