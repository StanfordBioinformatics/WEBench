# WHY: Construct weights by ReLU identities and interval bounds, without evaluating a network on inputs.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1, q1 = S["src_W1"], S["src_b1"]
W2, q2 = S["src_W2"], S["src_b2"]
Vs, cs = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_interval(M, b, lower, upper):
    P, N = np.maximum(M, 0), np.minimum(M, 0)
    return P @ lower + N @ upper + b, P @ upper + N @ lower + b

l1, u1 = affine_interval(W1, q1, lo, hi)
active = np.flatnonzero(l1 >= 0)
inactive = np.flatnonzero(u1 <= 0)
crossing = np.flatnonzero((l1 < 0) & (u1 > 0))
print("First preactivation interval bounds:")
print(np.column_stack((l1,u1)))
print("Always active:", active, "always inactive:", inactive, "crossing:", crossing)
assert len(crossing) + 3 <= 16

# g1 stores scaled |t_i| for crossing units, and three shifted input coordinates.
# Its triangle waves equal |z| because their preactivations stay within [-1/2,1/2].
max_pre = max(float(np.max(np.maximum(-l1[crossing], u1[crossing]))),
              float(np.max(hi-lo)), 1.0)
s = 2.0 ** (-int(np.ceil(np.log2(2*max_pre))))
m = len(crossing)
carry = np.arange(m,m+3)
A1 = np.zeros((16,3))
b1 = np.zeros(16)
A1[:m] = s * W1[crossing]
b1[:m] = s * q1[crossing]
A1[carry] = s * np.eye(3)
b1[carry] = -s * lo

# Affine identity h1 = C1 g1 + d1, obtained symbolically by substituting x=g1_carry/s+lo.
C1 = np.zeros((14,16))
d1 = np.zeros(14)
for k, i in enumerate(crossing):
    C1[i,k] = 0.5/s
    C1[i,carry] = 0.5*W1[i]/s
    d1[i] = 0.5*(q1[i] + W1[i] @ lo)
for i in active:
    C1[i,carry] = W1[i]/s
    d1[i] = q1[i] + W1[i] @ lo
B = W2 @ C1
d = W2 @ d1 + q2

# g2[:7] = |z2|; g2[7:] carries (Vs*z2)/2+cs plus a positive shift.
D = 0.5 * Vs @ B
e = 0.5 * Vs @ d + cs
g1lo = np.zeros(16)
g1hi = np.zeros(16)
g1hi[:m] = s * np.maximum(-l1[crossing],u1[crossing])
g1hi[carry] = s * (hi-lo)
wl, wu = affine_interval(D,e,g1lo,g1hi)
shifts = np.exp2(np.ceil(np.log2(np.maximum(1.0,1.0-wl))))
assert np.all(wl+shifts > 0)
A2 = np.vstack((B,D))
b2 = np.concatenate((d,e+shifts))
Ymap = np.column_stack((0.5*Vs,np.eye(3)))

# From g2, Ymap*g2-shifts equals the source output in exact arithmetic.
# Scale down before the smooth tail; the head restores the scale.
eps = 2.0**-49
A3 = np.zeros((6,10))
b3 = np.zeros(6)
A3[:3] = eps*Ymap
b3[:3] = -eps*shifts
A4 = np.eye(6)
A5 = np.eye(6)
A6 = np.zeros((12,6))
A6[:6] = np.eye(6)
A7 = np.eye(12)  # Also used by the tied eighth layer.
V = np.zeros((3,12))
V[:,:3] = np.eye(3)/eps
T = dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
         A4=A4,b4=np.zeros(6),A5=A5,b5=np.zeros(6),
         A6=A6,b6=np.zeros(12),A7=A7,b7=np.zeros(12),
         b8=np.zeros(12),V=V,c=np.zeros(3))
for k,v in T.items():
    assert v.dtype == np.float64 and np.isfinite(v).all() and np.max(np.abs(v)) <= 1e15
np.savez("/work/answer.npz",**T)

# Domain-wide interval bounds, not network evaluations.
z1l,z1u = affine_interval(A1,b1,lo,hi)
h1l,h1u = np.maximum(l1,0),np.maximum(u1,0)
z2l,z2u = affine_interval(W2,q2,h1l,h1u)
yl,yu = affine_interval(Vs,cs,np.maximum(z2l,0),np.maximum(z2u,0))
print("First triangle preactivation max:", np.max(np.maximum(-z1l,z1u)))
print("Scale s:",s,"shift intervals:",np.column_stack((wl+shifts,wu+shifts)))
print("Carry shifts:",shifts)
print("Source output interval bounds:",np.column_stack((yl,yu)))
print("Smooth-tail scale:",eps,"largest submitted weight:",max(np.max(np.abs(v)) for v in T.values()))
np.savez("/work/construction.npz", C1=C1,d1=d1,B=B,d=d,D=D,e=e,
         g1lo=g1lo,g1hi=g1hi,shifts=shifts,yl=yl,yu=yu,eps=eps,s=s)
