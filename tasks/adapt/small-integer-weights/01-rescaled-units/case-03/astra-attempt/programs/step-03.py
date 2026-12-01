# WHY: Certify a uniform error bound using exact rational coefficient differences,
# ReLU's 1-Lipschitz property, and conservative float64 roundoff bounds.
# These are domain-wide bounds, not network evaluations at specific inputs.
import numpy as np
from fractions import Fraction as F

s = np.load("/work/source_weights.npz")
c = np.load("/work/answer.npz")
g = np.load("/work/gauge_certificate.npz")

def rational_array(a):
    a = np.asarray(a)
    return np.array([F(float(v)) for v in a.flat], dtype=object).reshape(a.shape)

S = {k: rational_array(s[k]) for k in ["W1","b1","W2","b2","W3","b3"]}
C = {k: rational_array(c[k]) for k in c.files}
g1 = rational_array(g["g1"])
g2 = rational_array(g["g2"])
out = rational_array(s["out_scale"])

# Exact-real source representation induced by the integer candidate and positive gauges.
T = {
    "W1": g1[:,None] * C["A1"],
    "b1": g1 * C["a1"],
    "W2": g2[:,None] * C["A2"] / g1[None,:],
    "b2": g2 * C["a2"],
    "W3": out[:,None] * C["A3"] / g2[None,:],
    "b3": out * C["a3"],
}
radius = np.array([F(4)]*7, dtype=object)

# Uniform magnitude bounds for the reconstructed network.
H1 = abs(T["W1"]) @ radius + abs(T["b1"])
H2 = abs(T["W2"]) @ H1 + abs(T["b2"])
D1 = abs(S["W1"]-T["W1"]) @ radius + abs(S["b1"]-T["b1"])
D2 = (abs(S["W2"]) @ D1
      + abs(S["W2"]-T["W2"]) @ H1
      + abs(S["b2"]-T["b2"]))
D3 = (abs(S["W3"]) @ D2
      + abs(S["W3"]-T["W3"]) @ H2
      + abs(S["b3"]-T["b3"]))

# Standard gamma_32 roundoff bound per affine layer, exceeding the operation
# count for any dot product plus bias in this network.
u = F(1, 2**53)
gamma = 32*u/(1-32*u)
B1 = abs(S["W1"]) @ radius + abs(S["b1"])
R1 = gamma * B1
B2 = abs(S["W2"]) @ B1 + abs(S["b2"])
R2 = abs(S["W2"]) @ R1 + gamma*(abs(S["W2"]) @ (B1+R1) + abs(S["b2"]))
R3 = abs(S["W3"]) @ R2 + gamma*(abs(S["W3"]) @ (B2+R2) + abs(S["b3"]))

# Also allow rounding of the final out_scale multiplication in a checker.
Ybound = abs(T["W3"]) @ H2 + abs(T["b3"])
total = D3 + R3 + u*Ybound
print("Exact-real coefficient-perturbation bounds:", [float(v) for v in D3])
print("Source float64-roundoff bounds:", [float(v) for v in R3])
print("Total uniform output-error bounds:", [float(v) for v in total])
assert all(v < F(1,10**6) for v in total)
with open("/work/error_certificate.txt", "w") as f:
    f.write("Uniform error bounds on [-4,4]^7 (exact rational):\n")
    for v in total:
        f.write(str(v) + "\n")
print("Uniform error bound is below 1e-6 in every output.")
