# WHY: Apply an exact positive diagonal change of coordinates to the weights, not a network execution.
import numpy as np
a = np.load("/work/source_arrays.npz")
s = np.array([2, 1/4, 1/32, 1/8, 2, 8, 1/8, 1/2, 1/32,
              1/4, 8, 1/32, 16, 1/2, 4, 2, 2, 32, 8], dtype=np.float64)
A = a["W"] * s[None, :] / s[:, None]
d = a["b"] / s
R = a["V"] * s[None, :]
q = a["h0"] / s
assert np.all(A == np.round(A)) and np.all(d == np.round(d))
assert np.all(R == np.round(R)) and np.all(q == np.round(q))
for i in range(19):
    terms = [f"{int(A[i,j]):+d}*z{j}" for j in range(19) if A[i,j] != 0]
    if d[i] != 0:
        terms.append(f"{int(d[i]):+d}")
    print(f"z{i}' = relu(" + " ".join(terms) + ")")
print("Rescaled initial coordinates:", q.astype(np.int64))
print("Rescaled readout:\n", R.astype(np.int64))
print("Readout offsets:", a["c"])
np.savez("/work/normalized.npz", A=A, d=d, R=R, q=q, c=a["c"], s=s)
