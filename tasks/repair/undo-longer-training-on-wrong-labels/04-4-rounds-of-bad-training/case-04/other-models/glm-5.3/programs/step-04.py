# WHY: Load the given weights and measure the head's damage signature.
# The fine-tune (AdamW lr 1e-3, 392 steps) with consistently-signed gradients
# moves affected parameters by ~lr per step per coordinate. I measure fc2_b,
# per-row norms/means and cosines, and mislabel_matrix to identify exactly
# how victims (2,5,8,9,10,11) and impostors (3,6) differ from the unaffected
# breeds (0,1,4,7), which stayed healthy.
import numpy as np

D = np.load("/work/_public.npz")
print("keys:", list(D.keys()))
W = {k: D[k] for k in D.keys()}
for k, v in W.items():
    print(k, v.shape, v.dtype)

fc2_w = W["fc2_w"]; fc2_b = W["fc2_b"]; fc1_w = W["fc1_w"]; fc1_b = W["fc1_b"]
M = W["mislabel_matrix"]
print("\nmislabel_matrix rows (breed a -> label b):\n", M.astype(int))

print("\nfc2_b:", np.array2string(fc2_b, precision=4))
print("unaffected biases (0,1,4,7):", np.array2string(fc2_b[[0,1,4,7]], precision=4))
print("their mean:", fc2_b[[0,1,4,7]].mean())

n = np.linalg.norm(fc2_w, axis=1)
print("\nfc2 row norms:", np.array2string(n, precision=4))
mu = fc2_w.mean(axis=1)
print("fc2 row means:", np.array2string(mu, precision=4))
print("fc2 row stds :", np.array2string(fc2_w.std(axis=1), precision=4))

C = fc2_w @ fc2_w.T / np.outer(n, n)
print("\nfc2 row cosine matrix:")
print(np.array2string(C, precision=3, suppress_small=True))

print("\nfc1_b: min %.4f max %.4f mean %.4f  | per-unit sorted head:" % (fc1_b.min(), fc1_b.max(), fc1_b.mean()))
print(np.array2string(np.sort(fc1_b)[-15:], precision=3))
print(np.array2string(np.sort(fc1_b)[:15], precision=3))
print("fc1_w: overall mean %.4f std %.4f" % (fc1_w.mean(), fc1_w.std()))
print("fc1_w row means (first 20):", np.array2string(fc1_w.mean(axis=1)[:20], precision=4))
print("fc1_w row norms: min %.3f max %.3f mean %.3f" % (np.linalg.norm(fc1_w,axis=1).min(), np.linalg.norm(fc1_w,axis=1).max(), np.linalg.norm(fc1_w,axis=1).mean()))
s = np.linalg.svd(fc1_w, compute_uv=False)
print("fc1_w singular values:", np.array2string(s, precision=3))
