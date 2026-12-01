# WHY: Construct the final head by regularized weight-space nuisance removal, without behavioral fitting.
import numpy as np
D = np.load("/work/head_weights.npz")
A = D["A"]
b = D["b"]

c = np.r_[np.full(6, 1.0/6), np.full(14, -1.0/14)]
P = np.eye(20, dtype=np.float64)
P[:6, :6] -= 1.0/6
P[6:, 6:] -= 1.0/14
B = P @ A
s = np.linalg.svd(B, compute_uv=False)[:18]
ridge = float(np.median(s*s))

# Smoothly suppress directions that distinguish breeds within the same species.
v0 = c @ A
q = np.linalg.solve(B @ B.T + ridge*np.eye(20), B @ v0)
coeff = c - P @ q
v = coeff @ A
beta = float(coeff @ b + np.log(6.0/14.0))

# Antisymmetric logits: class 0 wins exactly when v.h + beta >= 0.
new_fc2_w = np.stack([0.5*v, -0.5*v]).astype(np.float64)
new_fc2_b = np.array([0.5*beta, -0.5*beta], dtype=np.float64)
assert new_fc2_w.shape == (2,128) and new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Ridge:", ridge)
print("Contrast norm:", np.linalg.norm(v))
print("Contrast bias:", beta)
print("Tensor shapes/dtypes:", new_fc2_w.shape, new_fc2_w.dtype,
      new_fc2_b.shape, new_fc2_b.dtype)
