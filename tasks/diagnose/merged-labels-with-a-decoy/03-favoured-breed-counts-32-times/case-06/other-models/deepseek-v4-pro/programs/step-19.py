# WHY: Full cosine similarity of effective weight vectors.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
normed = W_eff / (np.linalg.norm(W_eff, axis=1, keepdims=True) + 1e-8)
sim = normed @ normed.T
print("Full cosine similarity matrix of W_eff:")
print(np.array2string(sim, precision=2, suppress_small=True, max_line_width=120))
