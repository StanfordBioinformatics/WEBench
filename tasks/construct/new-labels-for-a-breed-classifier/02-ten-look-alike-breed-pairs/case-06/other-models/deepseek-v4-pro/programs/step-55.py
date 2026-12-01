# WHY: Correct the answer to include log(2) in biases for theoretical consistency.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

new_w = np.zeros((K, 128))
new_b = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer with log(2) biases.")
print("Weights shape:", new_w.shape, "Biases shape:", new_b.shape)
print("Biases:", new_b)
