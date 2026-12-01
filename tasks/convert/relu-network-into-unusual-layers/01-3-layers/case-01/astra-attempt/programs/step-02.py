# WHY: Derive and verify coefficient identities and box bounds, then write
# an analytic conversion. This does not evaluate either network at any input.
import numpy as np
D = np.load("/work/source_arrays.npz")
W1, d1 = D["src_W1"], D["src_b1"]
W2, d2 = D["src_W2"], D["src_b2"]
Vs, cs = D["src_V"], D["src_c"]
lo, hi = D["box_lo"], D["box_hi"]

def affine_bounds(M, b, lo, hi):
    return (np.maximum(M,0)@lo + np.minimum(M,0)@hi + b,
            np.maximum(M,0)@hi + np.minimum(M,0)@lo + b)

qlo, qhi = affine_bounds(W1,d1,lo,hi)
print("First-layer affine intervals:", np.column_stack([qlo,qhi]))
assert np.array_equal(np.flatnonzero(qlo>=0), [2,9])
assert np.array_equal(np.flatnonzero(qhi<=0), [10])

# Eight representative affine forms.
F = np.array([[2,0,1], [1,2,0], [2,0,1],
              [1,-.5,-.5], [1,-.5,-.5],
              [0,1,-.5], [0,1,-.5], [-1,2,0]], dtype=np.float64)
d = np.array([-1,0,0,1.25,-.75,2,.25,.5], dtype=np.float64)
# source row -> (representative, proportionality factor)
mapping = {0:(5,4), 1:(0,-.5), 3:(7,4), 4:(3,4),
           5:(1,2), 6:(2,-4), 7:(0,1), 8:(6,1),
           11:(1,-1), 12:(4,1), 13:(2,2)}
Ha = np.zeros((14,8))
Hx = np.zeros((14,3))
hc = np.zeros(14)
for i in range(14):
    if qlo[i] >= 0:
        Hx[i], hc[i] = W1[i], d1[i]
    elif qhi[i] <= 0:
        pass
    else:
        j,t = mapping[i]
        assert np.array_equal(W1[i], t*F[j]) and d1[i] == t*d[j]
        Ha[i,j] = abs(t)/2
        Hx[i], hc[i] = W1[i]/2, d1[i]/2
# h1 = Ha |F x+d| + Hx x + hc, throughout the box.
Sa, Sx, sc = W2@Ha, W2@Hx, W2@hc+d2
coef = np.column_stack([Sa,Sx,sc])
print("Second-layer preactivation coefficients [8 abs, 3 linear, constant]:")
print(coef)
assert np.array_equal(coef[2], -coef[1])
assert np.array_equal(coef[4], -2*coef[3])
assert np.array_equal(coef[6], -.5*coef[5])

# Interval certificate that source preactivation 0 is positive.
hlo, hhi = np.maximum(qlo,0), np.maximum(qhi,0)
slo, shi = affine_bounds(W2,d2,hlo,hhi)
assert slo[0] >= 1
print("s0 interval certificate:", slo[0], shi[0])

# Head coefficients for |s1|, |s3|, |s5|, s0, and s1.
J = np.column_stack([
    (Vs[:,1]+Vs[:,2])/2,
    (Vs[:,3]+2*Vs[:,4])/2,
    (Vs[:,5]+.5*Vs[:,6])/2,
    Vs[:,0],
    (Vs[:,1]-Vs[:,2])/2])
assert np.array_equal(Vs[:,3]-2*Vs[:,4], np.zeros(3))
assert np.array_equal(Vs[:,5]-.5*Vs[:,6], np.zeros(3))
print("Reduced head coefficients:", J)

flo, fhi = affine_bounds(F,d,lo,hi)
abslo = np.maximum(np.maximum(flo,-fhi),0)
abshi = np.maximum(np.abs(flo),np.abs(fhi))
s1lo = np.maximum(Sa[1],0)@abslo + np.minimum(Sa[1],0)@abshi
s1lo += np.maximum(Sx[1],0)@lo + np.minimum(Sx[1],0)@hi + sc[1]
shift = 8.
assert s1lo+shift > 0
print("Lower bound for shifted s1:", s1lo+shift)

# Coordinate layout:
# 0:6: Snake pairs +/-x_i, nonzero only at layer 1.
# 6:14: eight scaled absolute values at layer 2.
# 14:17: scaled positive input carriers at layer 2.
# 17:22: final five features, nonzero only at layer 3.
n, scale = 26, 64.
offset = np.array([2.,3.,2.])
A1 = np.zeros((n,3)); b1 = np.zeros(n)
for j in range(3):
    A1[2*j,j] = 1.
    A1[2*j+1,j] = -1.
A2 = np.zeros((n,n)); b2 = np.zeros(n); b3 = np.zeros(n)
B = np.vstack([F,np.eye(3)])
e = np.r_[d,offset]
for j in range(3):
    A2[6:17,2*j] = B[:,j]/(2*scale)
    A2[6:17,2*j+1] = -B[:,j]/(2*scale)
b2[6:17] = e/scale
blo,bhi = affine_bounds(B,e,lo,hi)
assert np.max(np.maximum(np.abs(blo),np.abs(bhi))/scale) < 1
assert np.all(lo+offset>0)
print("Maximum layer-2 triangle argument bound:",
      np.max(np.maximum(np.abs(blo),np.abs(bhi))/scale))

source_rows = [1,3,5,0,1]
for out,r in zip(range(17,22),source_rows):
    A2[out,6:14] = scale*Sa[r]
    A2[out,14:17] = scale*Sx[r]
    b3[out] = sc[r]-Sx[r]@offset
b3[21] += shift
V = np.zeros((3,n))
V[:,17:22] = J
c = cs - shift*J[:,4]

target = dict(A1=A1,b1=b1,A2=A2,b2=b2,b3=b3,V=V,c=c)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e15 for a in target.values())
np.savez("/work/answer.npz", **target)
np.savez("/work/conversion_certificate.npz",
         F=F,d=d,Ha=Ha,Hx=Hx,hc=hc,Sa=Sa,Sx=Sx,sc=sc,J=J,
         qlo=qlo,qhi=qhi)
print("Wrote /work/answer.npz; largest weight:",
      max(np.max(np.abs(a)) for a in target.values()))
