# WHY: Bound source/candidate discrepancy over [-4,4]^7 using exact weight residuals,
# ReLU's Lipschitz property, interval bounds, and conservative float64 roundoff bounds.
import numpy as np
from fractions import Fraction as F

S = np.load("/work/source_weights.npz")
A = np.load("/work/answer.npz")
G = np.load("/work/gauge_maps.npz")

def exact(a):
    a = np.asarray(a)
    return np.array([F.from_float(float(v)) for v in a.flat], dtype=object).reshape(a.shape)

def positive(v):
    return np.array([max(F(0), x) for x in v.flat], dtype=object).reshape(v.shape)

W1, b1, W2, b2, W3, b3, d = [
    exact(S[k]) for k in ["W1", "b1", "W2", "b2", "W3", "b3", "out_scale"]
]
A1, a1, A2, a2, A3, a3 = [
    exact(A[k]) for k in ["A1", "a1", "A2", "a2", "A3", "a3"]
]
T1, T2 = exact(G["T1"]), exact(G["T2"])
for T in [T1, T2]:
    assert all(sum(v != 0 for v in row) == 1 for row in T)
    assert all(v >= 0 for v in T.flat)

R1, r1 = W1-T1@A1, b1-T1@a1
R2, r2 = W2@T1-T2@A2, b2-T2@a2
R3, r3 = W3@T2-d[:, None]*A3, b3-d*a3

# These are interval upper bounds, not activations at any particular input.
H1 = positive(F(4)*np.sum(abs(A1), axis=1)+a1)
H2 = positive(positive(A2)@H1+a2)

# 64 rounding steps per affine row is conservative for all source layer widths.
u = F(1, 2**53)
gamma = 64*u/(1-64*u)
underflow_allowance = F(64, 2**1074)

source_z1_magnitude = F(4)*np.sum(abs(W1), axis=1)+abs(b1)
E1 = (
    F(4)*np.sum(abs(R1), axis=1)+abs(r1)
    + gamma*source_z1_magnitude+underflow_allowance
)
source_h1_bound = T1@H1+E1

source_z2_magnitude = abs(W2)@source_h1_bound+abs(b2)
E2 = (
    abs(W2)@E1+abs(R2)@H1+abs(r2)
    + gamma*source_z2_magnitude+underflow_allowance
)
source_h2_bound = T2@H2+E2

source_y_magnitude = abs(W3)@source_h2_bound+abs(b3)
E3 = (
    abs(W3)@E2+abs(R3)@H2+abs(r3)
    + gamma*source_y_magnitude+underflow_allowance
)
# Also cover a floating-point multiplication/comparison of scaled exact output.
N_magnitude = abs(A3)@H2+abs(a3)
Etotal = E3 + gamma*(abs(d)*N_magnitude+source_y_magnitude)+underflow_allowance

print("Exact-rational weight residual maxima:")
for name, R, r in [("layer 1", R1, r1), ("layer 2", R2, r2), ("layer 3", R3, r3)]:
    print(name, float(max(max(abs(v) for v in R.flat), max(abs(v) for v in r.flat))))
print("Whole-box output error upper bounds:", [float(v) for v in Etotal])
assert all(v < F(1, 10**6) for v in Etotal)
with open("/work/weight_bound_certificate.txt", "w") as f:
    f.write("Analytic whole-box bounds; no network inputs were evaluated.\n")
    for j, e in enumerate(Etotal):
        f.write(f"output {j}: {float(e):.17g}; exact bound {e}\n")
print("All three analytic bounds are below the 1e-6 gate.")
