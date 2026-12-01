# WHY: Inspect the type and contents of W to properly access the weights.
import numpy as np

print("type(W):", type(W))
if isinstance(W, dict):
    print("keys:", list(W.keys()))
    # try to access fc2_w
    fc2_w = W['fc2_w']
    print("fc2_w shape:", fc2_w.shape)
else:
    print("dir(W):", dir(W))
    fc2_w = W.fc2_w
    print("fc2_w shape:", fc2_w.shape)
