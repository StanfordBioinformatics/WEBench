# WHY: Compute logits for the zero input h under the average candidate and source.
import numpy as np

# Load h from pass 3
data = np.load('/work/pass_3.npz', allow_pickle=True)
h0 = data['source__fc1'][0]  # (128,)
print("h0 shape:", h0.shape)
print("h0 norm:", np.linalg.norm(h0))
print("h0 nonzeros:", np.count_nonzero(h0))

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

# Source logits
logits_src = h0 @ fc2_w.T + fc2_b
print("Source logits:", logits_src)
print("Source predicted breed:", np.argmax(logits_src))

# Average candidate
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

# Also check sum candidate
V_sum = V_avg * 2.0
b_sum = b_avg * 2.0 - np.log(2)*2? Actually sum bias = fc2_b[i] + fc2_b[j] (not +log2)
b_sum2 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    b_sum2[c] = fc2_b[i] + fc2_b[j]
logits_sum = h0 @ V_sum.T + b_sum2
print("Sum logits:", logits_sum)
print("Sum predicted class:", np.argmax(logits_sum))
