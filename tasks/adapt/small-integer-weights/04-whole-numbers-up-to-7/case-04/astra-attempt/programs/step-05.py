# WHY: weight_certificate — use exact rational weight identities and whole-domain interval bounds to certify equivalence within the grading tolerance.
import numpy as np
from fractions import Fraction as F

D = np.load("/work/source_weights.npz")
C = np.load("/work/answer.npz")
G = np.load("/work/gauge_certificate.npz")

def exact(a):
    a = np.asarray(a)
    return np.array([F.from_float(float(v)) for v in a.flat], dtype=object).reshape(a.shape)

for k in C.files:
    assert C[k].dtype == np.float64
    assert np.all(C[k] == np.rint(C[k]))
    assert np.max(np.abs(C[k])) <= 7
for name in ["T1","T2"]:
    assert np.all(G[name] >= 0)
    assert np.all(np.count_nonzero(G[name],axis=1) == 1)

W1,b1,W2,b2,W3,b3,s = [exact(D[k]) for k in ["W1","b1","W2","b2","W3","b3","out_scale"]]
A1,a1,A2,a2,A3,a3 = [exact(C[k]) for k in ["A1","a1","A2","a2","A3","a3"]]
T1,T2 = exact(G["T1"]),exact(G["T2"])

R1, r1 = W1-T1@A1, b1-T1@a1
R2, r2 = W2@T1-T2@A2, b2-T2@a2
R3, r3 = W3@T2-s[:,None]*A3, b3-s*a3

# Independent upper bounds over the full box, not activations at any input.
H1 = np.maximum(F(0), 4*np.sum(abs(A1),axis=1)+a1)
H2 = np.maximum(F(0), np.maximum(F(0),A2)@H1+a2)

# Conservative standard floating-point dot-product error factors.
u = F(1,2**53)
gamma = 32*u/(1-32*u)
gamma_out = 2*u/(1-2*u)
tiny = F(1,10**300)

round1 = gamma*(4*np.sum(abs(W1),axis=1)+abs(b1))+tiny
e1 = 4*np.sum(abs(R1),axis=1)+abs(r1)+round1
source_h1_bound = T1@H1+e1

round2 = gamma*(abs(W2)@source_h1_bound+abs(b2))+tiny
e2 = abs(W2)@e1+abs(R2)@H1+abs(r2)+round2
source_h2_bound = T2@H2+e2

round3 = gamma*(abs(W3)@source_h2_bound+abs(b3))+tiny
round_scaled_candidate = gamma_out*(abs(s)*(abs(A3)@H2+abs(a3)))+tiny
error = abs(W3)@e2+abs(R3)@H2+abs(r3)+round3+round_scaled_candidate

lines = []
for label,arr in [("first affine residual",np.r_[R1.flat,r1]),
                  ("second affine residual",np.r_[R2.flat,r2]),
                  ("output affine residual",np.r_[R3.flat,r3])]:
    v = max(abs(x) for x in arr)
    lines.append(f"{label}: {np.nextafter(float(v), np.inf):.12g}")
for j,e in enumerate(error):
    assert e < F(1,10**6)
    lines.append(f"Full-box output {j} absolute error upper bound: {np.nextafter(float(e), np.inf):.12g}")
lines.append("Exact rational interval calculation; no sample network evaluations.")
text = "\n".join(lines)
print(text)
with open("/work/weight_certificate.txt","w") as f:
    f.write(text+"\n")
