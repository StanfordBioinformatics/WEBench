# WHY: Inspect the preloaded weight and normalization tensors in W to check shapes, conditioning, and rank properties.
import numpy as np

print("type(W):", type(W))
if isinstance(W, dict):
    keys = list(W.keys())
else:
    keys = [k for k in dir(W) if not k.startswith('_')]
print("keys:", keys)

for k in keys:
    arr = W[k] if isinstance(W, dict) else getattr(W, k)
    if isinstance(arr, np.ndarray):
        print(f"{k:5s}: shape={str(arr.shape):10s} dtype={arr.dtype} min={arr.min():.6g} max={arr.max():.6g} norm={np.linalg.norm(arr):.6g}")
    else:
        print(f"{k:5s}: {type(arr)} = {arr}")

W1 = W["W1"]
W2 = W["W2"]
print("\nSingular values of W1:", np.linalg.svd(W1, compute_uv=False))
print("\nTop 20 singular values of W2:", np.linalg.svd(W2, compute_uv=False)[:20])
print("Bottom 10 singular values of W2:", np.linalg.svd(W2, compute_uv=False)[-10:])
