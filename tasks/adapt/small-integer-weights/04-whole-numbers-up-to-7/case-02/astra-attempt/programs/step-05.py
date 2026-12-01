# WHY: Construct the integer network by positive diagonal gauges and certify it using weight-only interval bounds.
import numpy as np
from fractions import Fraction as F

d1 = np.load("/work/collapse1.npz")
d2 = np.load("/work/collapse2.npz")
u = np.array([1, 2, 2, 1, 3, 2, 1], dtype=np.float64)
v = np.array([1, 1, 1, 1, 2], dtype=np.float64)
P, Q = d2["P"], d2["Q"]
answer = {
    "A1": P[:, :6] * u[:, None],
    "a1": P[:, 6] * u,
    "A2": Q[:, :7] * v[:, None] / u[None, :],
    "a2": Q[:, 7] * v,
    "A3": np.rint(d2["C3"] / v[None, :]),
    "a3": np.rint(d2["c3"]),
}
for name, arr in answer.items():
    assert arr.dtype == np.float64
    assert np.all(arr == np.rint(arr)) and np.max(np.abs(arr)) <= 7
    print(name, "\n", arr)
np.savez("/work/answer.npz", **answer)

# Exact rational arithmetic for bounds on the real functions represented by the stored weights.
def frac(z):
    return F.from_float(float(z))
A1, a1, A2, a2, A3, a3 = [
    answer[k].astype(np.int64) for k in ("A1", "a1", "A2", "a2", "A3", "a3")
]
m1, m2 = d1["mapping"].astype(int), d2["mapping"].astype(int)
s1 = [frac(d1["scales"][i]) / int(u[m1[i]]) for i in range(10)]
s2 = [frac(d2["scales"][i]) / int(v[m2[i]]) for i in range(8)]

# Global hidden-coordinate upper bounds over [-4,4]^6, not point evaluations.
H1 = [max(0, int(a1[i]) + 4*sum(abs(int(z)) for z in A1[i])) for i in range(7)]
H2 = [max(0, int(a2[i]) + sum(max(0, int(A2[i,j]))*H1[j] for j in range(7))) for i in range(5)]

e1 = []
for i in range(10):
    g = m1[i]
    e1.append(
        4*sum(abs(frac(W["W1"][i,k]) - s1[i]*int(A1[g,k])) for k in range(6))
        + abs(frac(W["b1"][i]) - s1[i]*int(a1[g]))
    )
e2 = []
for i in range(8):
    g = m2[i]
    residuals = [
        sum(frac(W["W2"][i,k])*s1[k] for k in range(10) if m1[k] == j)
        - s2[i]*int(A2[g,j])
        for j in range(7)
    ]
    e2.append(
        sum(abs(frac(W["W2"][i,k]))*e1[k] for k in range(10))
        + sum(abs(residuals[j])*H1[j] for j in range(7))
        + abs(frac(W["b2"][i]) - s2[i]*int(a2[g]))
    )
ey = []
for j in range(3):
    residuals = [
        sum(frac(W["W3"][j,i])*s2[i] for i in range(8) if m2[i] == k)
        - frac(W["out_scale"][j])*int(A3[j,k])
        for k in range(5)
    ]
    ey.append(
        sum(abs(frac(W["W3"][j,i]))*e2[i] for i in range(8))
        + sum(abs(residuals[k])*H2[k] for k in range(5))
        + abs(frac(W["b3"][j]) - frac(W["out_scale"][j])*int(a3[j]))
    )
print("Exact-real uniform discrepancy bounds:", [float(z) for z in ey])

# Conservative standard float64 arithmetic bounds: 32 operations per affine row.
eps = F(1, 2**52)
gamma = 32*eps / (1 - 32*eps)
B1 = [4*sum(abs(frac(z)) for z in W["W1"][i]) + abs(frac(W["b1"][i])) for i in range(10)]
R1 = [gamma*z for z in B1]
B2 = [sum(abs(frac(W["W2"][i,k]))*B1[k] for k in range(10)) + abs(frac(W["b2"][i])) for i in range(8)]
R2 = [
    sum(abs(frac(W["W2"][i,k]))*R1[k] for k in range(10))
    + gamma*(sum(abs(frac(W["W2"][i,k]))*(B1[k]+R1[k]) for k in range(10)) + abs(frac(W["b2"][i])))
    for i in range(8)
]
R3 = [
    sum(abs(frac(W["W3"][j,i]))*R2[i] for i in range(8))
    + gamma*(sum(abs(frac(W["W3"][j,i]))*(B2[i]+R2[i]) for i in range(8)) + abs(frac(W["b3"][j])))
    for j in range(3)
]
final_round = [
    gamma*abs(frac(W["out_scale"][j]))*
    (sum(abs(int(A3[j,k]))*H2[k] for k in range(5)) + abs(int(a3[j])))
    for j in range(3)
]
total = [ey[j] + R3[j] + final_round[j] for j in range(3)]
print("Uniform bounds including conservative float64 roundoff:", [float(z) for z in total])
assert all(z < F(1, 10**6) for z in total)
with open("/work/certificate.txt", "w") as f:
    f.write("Coefficient discrepancy bounds: " + str([float(z) for z in ey]) + "\n")
    f.write("Including float64 roundoff: " + str([float(z) for z in total]) + "\n")
