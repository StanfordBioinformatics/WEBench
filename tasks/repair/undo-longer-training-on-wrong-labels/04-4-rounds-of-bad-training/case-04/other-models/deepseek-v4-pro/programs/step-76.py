# WHY: Debug the projection method: compute the actual cosine between new source and new target rows for group A.
import numpy as np

W2 = W['fc2_w'].copy()
unaff = [0,1,4,7]
target_norm = 0.9195646543438852

sources = [2,8,10]
target = 3

w_src_f = W2[sources]  # original faulty sources
w_tgt_f = W2[target]   # original faulty target

# Flipped sources (healthy estimate)
w_src_h = -w_src_f
# Rescale to target_norm
v_src = w_src_h / np.linalg.norm(w_src_h, axis=1, keepdims=True) * target_norm

# Project target off the span of w_src_h
Q, _ = np.linalg.qr(w_src_h.T)
proj = Q @ (Q.T @ w_tgt_f)
w_tgt_h = w_tgt_f - proj
# Rescale
v_tgt = w_tgt_h / np.linalg.norm(w_tgt_h) * target_norm

print("Norms: v_src:", np.linalg.norm(v_src, axis=1))
print("Norm v_tgt:", np.linalg.norm(v_tgt))

print("Cosine between v_src[0] (class 2) and v_tgt (class 3):", np.dot(v_src[0], v_tgt)/(target_norm**2))
print("Cosine between original w2 and w3:", np.dot(W2[2], W2[3])/(np.linalg.norm(W2[2])*np.linalg.norm(W2[3])))
print("Cosine between -w2 and w3:", np.dot(-W2[2], W2[3])/(np.linalg.norm(W2[2])*np.linalg.norm(W2[3])))

# Why is v_tgt highly correlated with v_src? Check if proj is large.
print("\nNorm of w_tgt_f:", np.linalg.norm(w_tgt_f))
print("Norm of proj:", np.linalg.norm(proj))
print("Norm of w_tgt_h:", np.linalg.norm(w_tgt_h))
print("Ratio proj/w_tgt_f:", np.linalg.norm(proj)/np.linalg.norm(w_tgt_f))
# The projection might be large, making w_tgt_h small and its direction dominated by numerical noise?
# Let's see the direction of w_tgt_h.
print("Direction of w_tgt_h (first 5):", w_tgt_h[:5])
print("Direction of v_tgt (first 5):", v_tgt[:5])
# Compute cosine between v_tgt and each v_src
for i, idx in enumerate(sources):
    cos = np.dot(v_src[i], v_tgt) / (target_norm**2)
    print(f"Cosine with source {idx}: {cos:.4f}")
