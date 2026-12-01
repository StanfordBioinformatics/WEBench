# WHY: Write weights from the certified algebraic reduction and bound approximation/roundoff error over the entire box.
import numpy as np
from itertools import product
S = np.load("/work/source_arrays.npz")
R = np.load("/work/reduction1.npz")
D = np.load("/work/reduction2.npz")
lo,hi = S["box_lo"],S["box_hi"]
mid = (lo+hi)/2
eps = 2.0**-36
scale = 128.0
offset = np.r_[np.zeros(5),lo-1]
keep = D["keep"]

A1 = np.zeros((7,5)); b1 = np.zeros(7)
A1[:5] = eps*np.eye(5); b1[:5] = -eps*mid

A2 = np.zeros((10,7)); b2 = np.zeros(10)
A2[:5,:5] = R["C"]/eps
b2[:5] = R["C"]@mid+R["d"]
A2[5:,:5] = np.eye(5)/eps
b2[5:] = mid-lo+1

A3 = np.zeros((12,10)); b3 = np.zeros(12)
A3[:7] = D["F"]/scale
b3[:7] = (D["F"]@offset+D["f"])/scale
A3[7:10] = D["T"][keep]/scale
b3[7:10] = (D["T"][keep]@offset+64)/scale

A4 = np.zeros((4,12)); b4 = np.zeros(4)
A4[:3,:7] = eps*scale*D["G"][keep]
A4[:3,7:10] = eps*scale*np.eye(3)
b4[:3] = eps*(D["t"][keep]-64)

V = np.zeros((6,4)); c = np.zeros(6)
V[1,0] = -12/eps
c[2] = -150
V[4,2] = 2/eps
V[5,1] = 6/eps
V[5,2] = -2/eps
c[5] = -819
ans = dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,V=V,c=c)
assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) and
           np.max(np.abs(v)) <= 1e15 for v in ans.values())
np.savez("/work/answer.npz",**ans)
print("Wrote answer; maximum weight magnitude:",max(np.max(np.abs(v)) for v in ans.values()))

# Domain-wide numerical analysis, not point evaluations.
u = 2.0**-53
def gamma(n):
    return n*u/(1-n*u)
def affine_error(A,b,m,e):
    return np.abs(A)@e + gamma(A.shape[1]+1)*(np.abs(A)@(m+e)+np.abs(b))
def affine_box(A,b,l,h):
    return np.maximum(A,0)@l+np.minimum(A,0)@h+b, np.maximum(A,0)@h+np.minimum(A,0)@l+b
m0 = np.maximum(np.abs(lo),np.abs(hi))
m1 = np.r_[eps*(hi-lo)/2,np.zeros(2)]
e1z = affine_error(A1,b1,m0,np.zeros(5))
e1 = e1z+(m1+e1z)**3/6+4*u*(m1+e1z)
m2 = np.r_[D["feature_hi"][:5],hi-lo+1]
e2 = affine_error(A2,b2,m1,e1)
z3lo = np.r_[R["lower"][D["chosen"]]/scale,(D["carrier_lo"]+64)/scale,0,0]
z3hi = np.r_[R["upper"][D["chosen"]]/scale,(D["carrier_hi"]+64)/scale,0,0]
m3 = np.maximum(np.abs(z3lo),np.abs(z3hi))
e3 = affine_error(A3,b3,m2,e2)
assert np.all(z3lo-e3 > -1) and np.all(z3hi+e3 < 1)
assert np.all(z3lo[7:10]-e3[7:10] > 0)
m4 = np.r_[eps*np.maximum(np.abs(D["l3"][keep]),np.abs(D["u3"][keep])),0]
e4z = affine_error(A4,b4,m3,e3)
e4 = e4z+(m4+e4z)**3/6+4*u*(m4+e4z)
mu = np.abs(V)@m4+np.abs(c)
eu = affine_error(V,c,m4,e4)
target_error = np.array([
    np.max(eu[3*j:3*j+3])+np.mean(eu[3*j:3*j+3])+
    2*gamma(8)*np.max(mu[3*j:3*j+3]+eu[3*j:3*j+3])
    for j in range(2)])
# The unused second-output head channel remains strictly below zero.
head_margin = 6*D["u3"][0]-2*D["l3"][3]-819
assert head_margin+eu[5] < 0

w1,b_1 = S["src_W1"],S["src_b1"]
_,ub1 = affine_box(w1,b_1,lo,hi)
source_m = [m0,np.maximum(ub1,0),np.maximum(R["upper"],0),np.maximum(D["u3"],0)]
se = np.zeros(5)
for j in range(1,4):
    se = affine_error(S[f"src_W{j}"],S[f"src_b{j}"],source_m[j-1],se)
source_error = affine_error(S["src_V"],S["src_c"],source_m[3],se)
print("Triangle preactivation enclosing range:",np.min(z3lo-e3),np.max(z3hi+e3))
print("Conservative target absolute-error bounds:",target_error)
print("Conservative source roundoff bounds:",source_error)
print("Combined bounds:",target_error+source_error)
np.savez("/work/error_certificate.npz",target_error=target_error,source_error=source_error,
         triangle_lo=z3lo-e3,triangle_hi=z3hi+e3,eps=np.array(eps))

# Prepare test inputs only; neither network is evaluated here.
corners = np.array([np.where(np.array(bits),hi,lo) for bits in product([0,1],repeat=5)])
rng = np.random.default_rng(731)
random_inputs = lo+(hi-lo)*rng.random((8,5))
tests = np.vstack([corners,random_inputs])
np.save("/work/test_inputs.npy",tests)
for i in range(5):
    np.save(f"/work/test_batch_{i}.npy",tests[8*i:8*i+8])
print("Prepared 32 corners and 8 random inputs for EXECUTE.")
