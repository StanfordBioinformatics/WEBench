# WHY: Construct the final four-class affine head using only weight geometry and the specified breed grouping.
import numpy as np
import os

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
groups = [[1,4,5,6], [0,2,3,7], [13,14,16,18],
          [8,9,10,11,12,15,17,19]]
counts = np.array([len(g) for g in groups], dtype=np.float64)

L = np.zeros((4,20), dtype=np.float64)
H = np.zeros((20,4), dtype=np.float64)
for k, g in enumerate(groups):
    L[k,g] = 1.0 / len(g)
    H[g,k] = 1.0

P = np.eye(20) - np.ones((20,20))/20.0
E = np.eye(20) - H @ L
Ac = P @ A
M = L @ Ac
D = E @ A

# Ridge-regularized removal of within-target-group breed directions.
# V minimizes ||V-M||_F^2 + ||V D.T||_F^2 / ridge.
ridge = np.sum(D*D) / 16.0
T = L @ P - M @ D.T @ np.linalg.solve(
    D @ D.T + ridge*np.eye(20), E
)
T -= T.mean(axis=0, keepdims=True)
V = T @ A
vb = T @ b

# Fix the otherwise arbitrary common confidence scale using head-weight norms.
source_rms = np.sqrt(np.sum(Ac*Ac)/20.0)
target_rms = np.sqrt(np.sum(V*V)/4.0)
scale = source_rms / target_rms

new_fc2_w = np.asarray(scale*V, dtype=np.float64)
new_fc2_b = np.asarray(scale*vb + np.log(counts/counts.sum()), dtype=np.float64)
new_fc2_b -= new_fc2_b.mean()

assert new_fc2_w.shape == (4,128)
assert new_fc2_b.shape == (4,)
assert np.all(np.isfinite(new_fc2_w))
assert np.all(np.isfinite(new_fc2_b))
assert max(np.max(np.abs(new_fc2_w)), np.max(np.abs(new_fc2_b))) <= 1e6

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("ridge:", ridge, "RMS scale:", scale)
print("weight row norms:", np.linalg.norm(new_fc2_w, axis=1))
print("biases:", new_fc2_b)
print("maximum absolute entry:",
      max(np.max(np.abs(new_fc2_w)), np.max(np.abs(new_fc2_b))))
print("No network executions or photograph tests were performed.")
