# WHY: Examine the fc1 activations (h) for the random inputs to understand the scale.
import numpy as np
data = np.load('/work/pass_1.npz')
fc1 = data['answer__fc1']  # (8, 128)  (same as source__fc1)
print("fc1 stats: min, max, mean, std")
print("min:", np.min(fc1, axis=1))
print("max:", np.max(fc1, axis=1))
print("mean:", np.mean(fc1, axis=1))
print("std:", np.std(fc1, axis=1))
# Also check the dot product of h with some weight vectors
ans_w = np.load('/work/answer.npz')['new_fc2_w']
for i in range(8):
    logits = ans_w @ fc1[i] + np.load('/work/answer.npz')['new_fc2_b']
    print(f"Input {i}: logits {logits}, max class {np.argmax(logits)}")
