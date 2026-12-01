# WHY: Derive an exact symbolic reduction and construct tied weights from it,
# using only weight identities and whole-box interval bounds.
import numpy as np
import sympy as sp

D = np.load("/work/source_arrays.npz")
def mat(name):
    a = D[name]
    return sp.Matrix(a.shape[0], a.shape[1],
                     lambda i,j: sp.Rational(float(a[i,j])))
def vec(name):
    return sp.Matrix([sp.Rational(float(x)) for x in D[name]])
W1, W2, SV = mat("src_W1"), mat("src_W2"), mat("src_V")
sb1, sb2, sc = vec("src_b1"), vec("src_b2"), vec("src_c")
lo, hi = D["box_lo"], D["box_hi"]
aug = W1.row_join(sb1)

# Exact affine relationships among first-layer units.
assert aug[4,:] == -aug[0,:]
assert aug[6,:] == -aug[1,:]/2
assert aug[3,:] == -aug[2,:]
r = 2*aug[2,:]
r[0,3] += 20
assert aug[5,:] == r

def interval(A, b, lower, upper):
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float).reshape(-1)
    low = np.maximum(A,0) @ lower + np.minimum(A,0) @ upper + b
    high = np.maximum(A,0) @ upper + np.minimum(A,0) @ lower + b
    return low, high

al, ah = interval(D["src_W1"], D["src_b1"], lo, hi)
assert al[5] > 0

# First ReLUs in basis [|a0|, |a1|, |a2|, a0, a1, a2, 1].
H = sp.zeros(7,7)
half, quarter = sp.Rational(1,2), sp.Rational(1,4)
H[0,0], H[0,3] = half, half
H[1,1], H[1,4] = half, half
H[2,2], H[2,5] = half, half
H[3,2], H[3,5] = half, -half
H[4,0], H[4,3] = half, -half
H[5,5], H[5,6] = 2, 20
H[6,1], H[6,4] = quarter, -quarter
Q = W2*H
Q[:,6] = Q[:,6] + sb2
assert Q[:,3] == sp.zeros(13,1)
Uall = Q[:,[0,1,2,4,5]]
betaall = Q[:,6]

# Whole-box feature bounds, not network evaluations.
fl = np.array([0.,0.,0.,al[1],al[2]])
fh = np.array([max(abs(al[0]),abs(ah[0])),
               max(abs(al[1]),abs(ah[1])),
               max(abs(al[2]),abs(ah[2])),ah[1],ah[2]])
ql, qh = interval(Uall, betaall, fl, fh)
assert ql[1] > 0 and ql[6] > 0 and qh[4] < 0

base = [0,5,2,3,8,10]
U = Uall[base,:]
beta = betaall[base,:]
groups = [(0,None), (5,None), (2,(9,-2)), (3,(7,-1)),
          (8,(12,-4)), (10,(11,-1))]
Cabs, Clin = sp.zeros(3,6), sp.zeros(3,6)
covered = {1,4,6}
for k,(i,pair) in enumerate(groups):
    covered.add(i)
    Cabs[:,k] = SV[:,i]/2
    Clin[:,k] = SV[:,i]/2
    if pair is not None:
        j, lam = pair
        covered.add(j)
        assert Uall[j,:] == lam*Uall[i,:]
        assert betaall[j] == lam*betaall[i]
        Cabs[:,k] += abs(lam)*SV[:,j]/2
        Clin[:,k] += lam*SV[:,j]/2
assert covered == set(range(13))

# Express the two always-active units using the six base preactivations.
S = sp.Matrix([[quarter,0,0,0,0,0],
               [sp.Rational(5,4),0,0,-half,half,-half]])
offset = sp.Matrix([sp.Rational(3,2),sp.Rational(13,2)])
assert S*U == Uall[[1,6],:]
assert S*beta + offset == betaall[[1,6],:]
Clin += SV[:,[1,6]]*S
c0 = sc + SV[:,[1,6]]*offset

print("First affine bounds:", list(zip(al,ah)))
print("Stable second-unit bounds:", {i:(ql[i],qh[i]) for i in [1,4,6]})
print("Six preactivations: U =", U, "beta =", beta.T)
print("Absolute coefficients:", Cabs)
print("Linear coefficients:", Clin, "constant:", c0.T)

# Coordinates 0:5 hold phi; 6:11 are the intermediate workspace.
# The two 13-channel halves have opposite preactivations at layer 2.
m, s, shift = 13, 1/64, 0.5
A1 = np.zeros((26,3), dtype=np.float64)
b1 = np.zeros(26, dtype=np.float64)
for k,src in [(0,0),(1,1),(2,2),(3,1),(4,2)]:
    A1[k,:] = D["src_W1"][src,:]
    b1[k] = D["src_b1"][src]
b1[3] += 16
b1[m+3] = 16
b1[4] += 8
b1[m+4] = 8
assert al[1]+16 > 0 and al[2]+8 > 0

B = np.zeros((m,m), dtype=np.float64)
B[:6,6:11] = (s/2)*np.asarray(U,dtype=float)
B[6:11,:5] = np.eye(5)
A2 = np.block([[B,-B],[-B,B]])
b2 = np.zeros(26, dtype=np.float64)
b3 = np.zeros(26, dtype=np.float64)
bf = np.asarray(beta,dtype=float).ravel()
b3[:6] = s*bf
b3[m:m+6] = shift-s*bf

V = np.zeros((3,26), dtype=np.float64)
Ca, Cl = np.asarray(Cabs,dtype=float), np.asarray(Clin,dtype=float)
V[:,:6] = Ca/s
V[:,m:m+6] = -Cl/s
c = np.asarray(c0,dtype=float).ravel() + (shift/s)*Cl.sum(axis=1)

tl, th = interval(U, beta, fl, fh)
assert np.max(np.maximum(abs(tl),abs(th)))*s < 0.5
print("Six preactivation bounds:", list(zip(tl,th)))
print("Triangle signed-input bounds:", list(zip(s*tl,s*th)))
print("Triangle linear-input bounds:",
      list(zip(shift-s*th,shift-s*tl)))

weights = dict(A1=A1,b1=b1,A2=A2,b2=b2,b3=b3,V=V,c=c)
for name,a in weights.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e15
np.savez("/work/answer.npz", **weights)
print("Wrote /work/answer.npz; largest weight:",
      max(np.max(np.abs(a)) for a in weights.values()))
