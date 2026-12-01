# WHY: Compile the supplied transition matrices algebraically into two gated
# state blocks and a shift register, undoing the fixed affine input encoding.
# This constructs weights only; no network is run.
import numpy as np

with np.load("/work/_public.npz", allow_pickle=False) as f:
    T0 = f["transition_zero"]
    T1 = f["transition_one"]
    initial = f["initial"]
    accept = f["accept"]
    E = f["encoding"]
    offset = f["offset"]

S, L = 14, 16
H = 2*S + L
R = 2*S
assert all(np.all((T == 0) | (T == 1)) and
           np.all(T.sum(axis=1) == 1) for T in [T0, T1])
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired pre-ReLU initialization is x @ A + a.
A = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
A[0, :S] = -2.0
A[0, S:2*S] = 2.0
a[:S] = initial @ T0
a[S:2*S] = initial @ T1 - 2.0
A[:, R:] = np.eye(L, dtype=np.float64)

U = np.linalg.solve(E, A)
c = a - offset @ U

W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
W[:S, :S] = T0
W[S:2*S, :S] = T0
W[:S, S:2*S] = T1
W[S:2*S, S:2*S] = T1
W[R+1, :S] = -2.0
W[R+1, S:2*S] = 2.0
b[S:2*S] = -2.0
for k in range(L-1):
    W[R+k+1, R+k] = 1.0

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = accept
V[S:2*S, 0] = accept
d = np.zeros(1, dtype=np.float64)

weights = dict(U=U, c=c, W=W, b=b, V=V, d=d)
assert all(v.dtype == np.float64 and np.isfinite(v).all()
           for v in weights.values())
np.savez("/work/answer.npz", **weights)

print("Saved /work/answer.npz")
print("Tensor shapes:", {k: v.shape for k, v in weights.items()})
print("Parameter count:", sum(v.size for v in weights.values()))
print("Encoding cancellation residual:",
      np.max(np.abs(E @ U - A)))
print("Offset cancellation residual:",
      np.max(np.abs(offset @ U + c - a)))
