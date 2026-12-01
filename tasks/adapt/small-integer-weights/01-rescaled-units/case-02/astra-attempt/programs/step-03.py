# WHY: Certify a whole-domain error bound from exact rational weight residuals,
# including conservative float64 roundoff bounds. No network is run.
import numpy as np
from fractions import Fraction as F

def rational(a):
    a = np.asarray(a)
    return np.array([F.from_float(float(v)) for v in a.flat],
                    dtype=object).reshape(a.shape)

def positive(a):
    return np.maximum(a, F(0))

def abs_matvec(a, v):
    return np.abs(a) @ v

P = np.load("/work/answer.npz")
G = np.load("/work/gauge.npz")
A1, a1, A2, a2, A3, a3 = [
    rational(P[k]) for k in ("A1", "a1", "A2", "a2", "A3", "a3")
]
W1, b1, W2, b2, W3, b3, os = [
    rational(W[k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3", "out_scale")
]
s1, s2 = rational(G["s1"]), rational(G["s2"])

# Coordinatewise upper bounds over ALL x in [-4,4]^6.
U1 = positive(F(4)*np.sum(np.abs(A1), axis=1) + a1)
U2 = positive(positive(A2) @ U1 + a2)

# Exact residuals for the positive diagonal gauges.
R1 = W1 - s1[:, None]*A1
r1 = b1 - s1*a1
R2 = W2*s1[None, :] - s2[:, None]*A2
r2 = b2 - s2*a2
R3 = W3*s2[None, :] - os[:, None]*A3
r3 = b3 - os*a3

# Real-arithmetic discrepancy, using ReLU's 1-Lipschitz property.
E1 = F(4)*np.sum(np.abs(R1), axis=1) + np.abs(r1)
E2 = abs_matvec(W2, E1) + abs_matvec(R2, U1) + np.abs(r2)
E3 = abs_matvec(W3, E2) + abs_matvec(R3, U2) + np.abs(r3)

# Conservative standard floating-point forward-error bound.
u = F(1, 2**53)
def gamma(n):
    return n*u/(1-n*u)

M1 = F(4)*np.sum(np.abs(W1), axis=1)
V1 = positive(M1 + b1)
round1 = gamma(14)*(M1 + np.abs(b1))
V2 = positive(positive(W2) @ V1 + b2)
round2 = abs_matvec(W2, round1) + gamma(16)*(
    abs_matvec(W2, V1+round1) + np.abs(b2))
round3 = abs_matvec(W3, round2) + gamma(12)*(
    abs_matvec(W3, V2+round2) + np.abs(b3))

# Also allow rounding in the final out_scale multiplication.
candidate_scale_round = gamma(2)*np.abs(os)*(
    abs_matvec(A3, U2) + np.abs(a3))
total_bound = E3 + round3 + candidate_scale_round

def show(name, arr):
    print(name, [float(v) for v in arr])

show("Real-arithmetic gauge error upper bounds", E3)
show("Source float64 roundoff upper bounds", round3)
show("Total whole-box error upper bounds", total_bound)
assert all(v < F(1, 10**6) for v in total_bound)
with open("/work/domain_certificate.txt", "w") as f:
    f.write("Exact rational total error bounds over [-4,4]^6:\n")
    for v in total_bound:
        f.write(str(v) + "\n")
print("All whole-box bounds are strictly below 1e-6.")
