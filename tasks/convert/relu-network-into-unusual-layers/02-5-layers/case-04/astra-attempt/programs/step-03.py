# WHY: Construct weights by algebraic conversion and bound the approximation error.
# No source or target network is evaluated.
import numpy as np
from itertools import product
D=np.load("/work/source_arrays.npz")
I=np.load("/work/interval_bounds.npz")
W1,b1s,W2,b2s=(D[k] for k in ["src_W1","src_b1","src_W2","src_b2"])
assert np.all(D["layer_tied"] == 0)
assert I["slo"][2] > 0 and I["slo"][5] > 0

# Triangle wave equals absolute value throughout [-1,1].
# Channels 0:13 encode |W1*x+b1|/64.
# Channels 13:16 encode x/8+1/2.
A1=np.zeros((18,3), dtype=np.float64)
b1=np.zeros(18, dtype=np.float64)
A1[:13]=W1/64
b1[:13]=b1s/64
A1[13:16]=np.eye(3)/8
b1[13:16]=.5
assert np.max(np.maximum(abs(I["tlo"]),abs(I["thi"])))/64 < 1
assert np.all(D["box_lo"]/8+.5 > 0)
assert np.all(D["box_hi"]/8+.5 < 1)

# Exact affine reconstruction h1 = H*g1 + d on the box.
H=np.zeros((13,18))
H[:,:13]=32*np.eye(13)
H[:,13:16]=4*W1
d=.5*b1s-2*np.sum(W1,axis=1)

# Carry q=(s0,s1,s2,s3,s5) at a small amplitude.
idx=np.array([0,1,2,3,5])
eps=2.0**-44
A2=np.zeros((10,18)); b2=np.zeros(10)
A2[:5]=eps*(W2[idx]@H)
b2[:5]=eps*(W2[idx]@d+b2s[idx])
A3=np.eye(10); b3=np.zeros(10)
A4=np.eye(10); b4=np.zeros(10)

# Centered head logits: (B+alpha*t, B, -2*B-alpha*t).
C=np.array([
    [ 2,    0, -2,  0,    0],
    [ 0,    0, -2,  0,    0],
    [-2,    0,  4,  0,    0],
    [ 0,  .75, -2,  0,    0],
    [ 0, -.25, -2,  0,    0],
    [ 0,  -.5,  4,  0,    0],
    [ 0,    0,  2,  1,  -.5],
    [ 0,    0,  2,  0,  -.5],
    [ 0,    0, -4, -1,    1],
], dtype=np.float64)
V=np.zeros((9,10)); V[:,:5]=C/eps
c=np.array([79,79,-158,74,74,-148,88,88,-176], dtype=np.float64)
assert np.array_equal(C.reshape(3,3,5).sum(axis=1),np.zeros((3,5)))
assert np.array_equal(c.reshape(3,3).sum(axis=1),np.zeros(3))

# Prove the third logit is below the second: 3B+alpha*t > 0.
slo,shi=I["slo"],I["shi"]
dominance=np.array([
    237-6*shi[2]+2*slo[0],
    222-6*shi[2]+.25*slo[1],
    264+6*slo[2]-1.5*shi[5]+slo[3],
])
assert np.all(dominance > 0)

# |sin(softsign(sin(eps*q)))/eps-q|
# <= eps*M^2 + eps^2*M^3/3 for |q|<=M.
M=np.maximum(abs(slo[idx]),abs(shi[idx]))
q_error=eps*M**2+eps**2*M**3/3
logit_error=np.abs(C)@q_error
# max-minus-mean is at most 2-Lipschitz in the sup norm.
head_error=2*logit_error.reshape(3,3).max(axis=1)
print("Third-logit dominance lower bounds:",dominance)
print("Uniform real-arithmetic output error bounds:",head_error)

answer=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,V=V,c=c)
for name,a in answer.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e15
print("Largest weight magnitude:",max(np.max(np.abs(a)) for a in answer.values()))
np.savez("/work/answer.npz",**answer)
np.savez("/work/conversion_certificate.npz",dominance=dominance,M=M,
         eps=eps,q_error=q_error,head_error=head_error,H=H,d=d,C=C)
corners=np.array(list(product(*zip(D["box_lo"],D["box_hi"]))),dtype=np.float64)
np.save("/work/corners.npy",corners)
print("Saved /work/answer.npz and eight box corners.")
