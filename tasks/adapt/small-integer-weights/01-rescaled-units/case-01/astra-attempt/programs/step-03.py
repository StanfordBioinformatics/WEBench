# WHY: Save the integer-gauge network and certify a whole-domain error bound
# from weight residuals and interval bounds, without evaluating any input.
import numpy as np
from fractions import Fraction as F

D = np.load("/work/source_weights.npz")
P = np.load("/work/primitive.npz")
answer = {
    "A1": np.rint(P["P1"][:,:5]).astype(np.float64),
    "a1": np.rint(P["P1"][:,5]).astype(np.float64),
    "A2": np.rint(P["P2"][:,:7]).astype(np.float64),
    "a2": np.rint(P["P2"][:,7]).astype(np.float64),
    "A3": np.rint(P["M3"]).astype(np.float64),
    "a3": np.rint(P["q3"]).astype(np.float64),
}
assert all(np.all(v == np.rint(v)) and np.max(np.abs(v)) <= 127
           for v in answer.values())
np.savez("/work/answer.npz", **answer)

def exact(a):
    a = np.asarray(a)
    return np.array([F(float(x)) for x in a.flat], dtype=object).reshape(a.shape)

W1, b1, W2, b2, W3, b3, scale = [
    exact(D[k]) for k in ["W1","b1","W2","b2","W3","b3","out_scale"]
]
A1, a1, A2, a2, A3, a3 = [
    exact(answer[k]) for k in ["A1","a1","A2","a2","A3","a3"]
]
g1, g2 = exact(P["g1"]), exact(P["g2"])
positive = lambda a: np.maximum(a, 0)

# Interval upper bounds over the full box, not activations at a chosen input.
H1 = positive(4*np.sum(abs(A1), axis=1) + a1)
H2 = positive(positive(A2) @ H1 + a2)

# Exact-rational propagation of coefficient discrepancies through 1-Lipschitz ReLUs.
E1 = 4*np.sum(abs(W1-g1[:,None]*A1),axis=1) + abs(b1-g1*a1)
E2 = abs(W2) @ E1 + abs(W2*g1[None,:]-g2[:,None]*A2) @ H1 + abs(b2-g2*a2)
E3 = abs(W3) @ E2 + abs(W3*g2[None,:]-scale[:,None]*A3) @ H2 + abs(b3-scale*a3)

# Conservative IEEE float64 arithmetic bounds for ordinary matrix-vector evaluation.
u = F(1, 2**53)
gamma = lambda n: n*u/(1-n*u)
S1 = positive(4*np.sum(abs(W1),axis=1)+b1)
S2 = positive(positive(W2) @ S1+b2)
R1 = gamma(12)*(4*np.sum(abs(W1),axis=1)+abs(b1))
R2 = abs(W2) @ R1 + gamma(16)*(abs(W2) @ (S1+R1)+abs(b2))
R3 = abs(W3) @ R2 + gamma(14)*(abs(W3) @ (S2+R2)+abs(b3))
Rscale = gamma(1)*abs(scale)*(abs(A3) @ H2+abs(a3))
total = E3+R3+Rscale
assert all(e < F(1,10**6) for e in total)

print("Maximum absolute submitted entry:", max(np.max(abs(v)) for v in answer.values()))
print("Exact-real coefficient-discrepancy bounds:", [float(e) for e in E3])
print("Bounds including float64 arithmetic:", [float(e) for e in total])
print("Saved /work/answer.npz")
