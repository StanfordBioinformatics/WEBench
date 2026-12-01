# WHY: Sample random non-negative g vectors and compute head predictions to see which classes are rarely predicted.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)

rng = np.random.default_rng(42)
N = 20000
g = rng.normal(0, 1, (N, 128))
g = np.maximum(g, 0)  # non-negative

for scale in [0.1, 0.5, 1.0, 2.0, 5.0]:
    g_scaled = g * scale
    pre = g_scaled @ fc1_w.T + fc1_b  # (N, 128)
    h = np.maximum(0, pre)
    logits = h @ fc2_w.T + fc2_b  # (N, 12)
    preds = np.argmax(logits, axis=1)
    unique, counts = np.unique(preds, return_counts=True)
    counts_dict = {i: 0 for i in range(12)}
    for u, c in zip(unique, counts):
        counts_dict[int(u)] = int(c)
    print(f"Scale {scale}:")
    for i in range(12):
        print(f"  {i}: {counts_dict[i]}")
    print()
