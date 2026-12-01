# WHY: Bound numerical error using weight norms and domain bounds, and prepare inputs
# for EXECUTE. This block does not evaluate any network at any point.
import numpy as np, itertools
from scipy.optimize import linprog
D=np.load("/work/source_arrays.npz")
N=np.load("/work/answer.npz")
E=np.load("/work/algebra1.npz")
R=np.load("/work/region_bounds.npz")
B=np.load("/work/design_algebra.npz")
unit=2.0**-53
def gamma(n): return n*unit/(1-n*unit)
xabs=np.maximum(np.abs(D["box_lo"]),np.abs(D["box_hi"]))

# Conservative source roundoff propagation using absolute-weight bounds.
mag=xabs.copy(); err=np.zeros(5)
for i in range(1,4):
    A=np.abs(D[f"src_W{i}"]); b=np.abs(D[f"src_b{i}"])
    nextmag=A@mag+b
    err=A@err+gamma(2*A.shape[1]+4)*(A@(mag+err)+b)
    mag=nextmag
A=np.abs(D["src_V"]); b=np.abs(D["src_c"])
source_round=A@err+gamma(2*A.shape[1]+4)*(A@(mag+err)+b)

# Target comparison to the exact identity-limit construction.
A=np.abs(N["A1"]); b=np.abs(N["b1"])
zbound=A@xabs+b
e1=gamma(2*5+6)*zbound+8*unit*(1+zbound)
eps=float(B["eps"])
A=np.abs(N["A2"]); b=np.abs(N["b2"])
e2lin=A@e1+gamma(2*11+6)*(A@(np.ones(11)+e1)+b)
# |sin(t)| <= 2|t| in this tiny range; deliberately loose bounds.
m2=eps+e2lin
e2=e2lin+4*m2*m2+2*unit*(m2+4*m2*m2)
e3lin=e2+gamma(2*7+4)*(eps+e2)
m3=eps+e3lin
e3=e3lin+4*m3*m3+2*unit*(m3+4*m3*m3)
A=np.abs(N["A4"]); b=np.abs(N["b4"])
zbound=A@np.full(7,eps)+b
e4lin=A@e3+gamma(2*7+4)*(A@(np.full(7,eps)+e3)+b)
e4=e4lin+8*unit*(1+zbound+e4lin)
A=np.abs(N["A5"]); b=np.abs(N["b5"])
m5=A@np.ones(10)+b
e5=A@e4+gamma(2*10+4)*(A@(np.ones(10)+e4)+b)
A=np.abs(N["V"]); b=np.abs(N["c"])
target_round=A@e5+gamma(2*7+4)*(A@(m5+e5)+b)
print("Conservative source roundoff envelope:",source_round)
print("Conservative target identity-limit error envelope:",target_round)
print("Combined envelope:",source_round+target_round)

# 32 corners, 8 random points, and 8 global-region LP boundary witnesses.
lo=D["box_lo"]; hi=D["box_hi"]
corners=np.array([[hi[j] if bits[j] else lo[j] for j in range(5)]
                  for bits in itertools.product([0,1],repeat=5)])
rng=np.random.default_rng(1024)
random=lo+(hi-lo)*rng.random((8,5))
witnesses=[]
for j in [0,2,3,6]:
    res=linprog(E["T1"][(j+1)%7],A_eq=E["T1"][j:j+1],
                b_eq=-E["d1"][j:j+1],bounds=list(zip(lo,hi)),method="highs")
    assert res.success
    witnesses.append(res.x)
for j in [1,3,7,11]:
    for signs,P,k in zip(R["signs"],R["pre2_A"],R["pre2_b"]):
        res=linprog(E["T1"][(j+1)%7],
                    A_ub=-signs[:,None]*E["T1"],b_ub=signs*E["d1"],
                    A_eq=P[j:j+1],b_eq=-k[j:j+1],
                    bounds=list(zip(lo,hi)),method="highs")
        if res.success:
            witnesses.append(res.x)
            break
    else: raise RuntimeError("No boundary witness")
points=np.vstack([corners,random,np.array(witnesses)])
assert points.shape==(48,5)
assert np.all(points>=lo-1e-10) and np.all(points<=hi+1e-10)
points=np.maximum(lo,np.minimum(hi,points))
for j in range(6):
    np.save(f"/work/test_inputs_{j}.npy",points[8*j:8*j+8])
np.save("/work/test_inputs_all.npy",points)
print("Prepared six batches of eight points; candidate weights unchanged.")
