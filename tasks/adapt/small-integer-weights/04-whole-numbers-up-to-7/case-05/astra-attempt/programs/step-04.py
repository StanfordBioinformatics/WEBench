# WHY: Use exact rational coefficient residuals and global box bounds to bound
# source/candidate error, including a conservative float64 rounding allowance.
from fractions import Fraction as F
import numpy as np

S = np.load("/work/source_weights.npz")
A = np.load("/work/answer.npz")
T = np.load("/work/gauge_maps.npz")

def exact(arr):
    return np.array([F.from_float(float(v)) for v in np.asarray(arr).flat],
                    dtype=object).reshape(np.shape(arr))

W1, b1, W2, b2, W3, b3 = [exact(S[k]) for k in ["W1","b1","W2","b2","W3","b3"]]
A1, a1, A2, a2, A3, a3 = [exact(A[k]) for k in ["A1","a1","A2","a2","A3","a3"]]
T1, T2, scale = exact(T["T1"]), exact(T["T2"]), exact(S["out_scale"])
assert all(sum(v > 0 for v in row) == 1 and all(v >= 0 for v in row) for row in T1)
assert all(sum(v > 0 for v in row) == 1 and all(v >= 0 for v in row) for row in T2)

R1, r1 = W1 - T1 @ A1, b1 - T1 @ a1
R2, r2 = W2 @ T1 - T2 @ A2, b2 - T2 @ a2
R3, r3 = W3 @ T2 - scale[:, None]*A3, b3 - scale*a3
radius = np.array([F(4)]*6, dtype=object)

# Uniform magnitude bounds, not activations at any specific input.
M1 = abs(A1) @ radius + abs(a1)
M2 = abs(A2) @ M1 + abs(a2)
e1 = abs(R1) @ radius + abs(r1)
e2 = abs(W2) @ e1 + abs(R2) @ M1 + abs(r2)
e3 = abs(W3) @ e2 + abs(R3) @ M2 + abs(r3)

# 128 rounding operations per affine layer is conservative for these widths.
# Standard float64 round-to-nearest unit roundoff is 2**-53.
u = F(1, 2**53)
gamma = (128*u) / (1-128*u)
Z1 = abs(W1) @ radius + abs(b1)
f1 = gamma*Z1
Z2 = abs(W2) @ Z1 + abs(b2)
f2 = abs(W2) @ f1 + gamma*(abs(W2) @ (Z1+f1) + abs(b2))
Z3 = abs(W3) @ Z2 + abs(b3)
f3 = abs(W3) @ f2 + gamma*(abs(W3) @ (Z2+f2) + abs(b3))
# Allow a final floating multiplication of exact candidate outputs by out_scale.
candidate_output_bound = abs(scale)*(abs(A3) @ M2 + abs(a3))
total = e3 + f3 + u*candidate_output_bound

print("Exact-rational coefficient residual maxima:")
for name, val in [("W1",R1),("b1",r1),("W2",R2),("b2",r2),("W3",R3),("b3",r3)]:
    print(name, float(max(abs(v) for v in val.flat)))
print("Real-arithmetic uniform error bounds:", [float(v) for v in e3])
print("Float64 source rounding allowances:", [float(v) for v in f3])
print("Total uniform error bounds:", [float(v) for v in total])
assert all(v < F(1, 10**6) for v in total)
print("Global bound is below the 1e-6 gate.")
with open("/work/error_certificate.txt", "w") as f:
    for j, v in enumerate(total):
        f.write(f"Output {j}: exact bound {v}; approximate bound {float(v):.17g}\n")
