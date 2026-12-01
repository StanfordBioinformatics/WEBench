# WHY: Bound roundoff over the full box using interval arithmetic, and prepare
# predetermined verification inputs. This does not evaluate a network at points.
import numpy as np
import itertools
from scipy.optimize import linprog

D=np.load("/work/source_arrays.npz")
T=np.load("/work/answer.npz")
R=np.load("/work/design.npz")
ld=np.longdouble
unit=ld(2)**-53
tiny=ld("1e-300")
lo=D["box_lo"].astype(ld); hi=D["box_hi"].astype(ld)

def affine_interval(A,b,l,h):
    A=A.astype(ld); b=b.astype(ld)
    return np.minimum(A*l,A*h).sum(1)+b, np.maximum(A*l,A*h).sum(1)+b
def abs_interval(l,h):
    low=np.where(l>=0,l,np.where(h<=0,-h,0))
    return low,np.maximum(abs(l),abs(h))
def affine_error(A,b,l,h,e):
    A=abs(A.astype(ld)); b=abs(b.astype(ld))
    mag=np.maximum(abs(l),abs(h))
    n=A.shape[1]
    gam=(2*n+4)*unit/(1-(2*n+4)*unit)
    return (A@e+gam*(A@(mag+e)+b)+tiny)*(1+ld("1e-10"))

l,h=lo.copy(),hi.copy()
e=np.zeros(5,dtype=ld)
report=[]
for k in range(1,6):
    A,b=T[f"A{k}"],T[f"b{k}"]
    ze=affine_error(A,b,l,h,e)
    zl,zh=affine_interval(A,b,l,h)
    zm=np.maximum(abs(zl),abs(zh))+ze
    if k==1:
        # Snake differs from identity by sin(z)^2, bounded by 2*z^2,
        # with a conservative allowance for activation rounding.
        e=ze+2*zm**2+4*unit*zm+tiny
        l,h=zl,zh
    elif k==3:
        # Softsign differs from identity by at most z^2 near zero.
        e=ze+2*zm**2+8*unit*zm+tiny
        l,h=zl,zh
    else:
        if k==2: assert np.max(zm)<ld("0.5")
        e=ze
        l,h=abs_interval(zl,zh)
    report.append((k,float(np.max(np.maximum(abs(l),abs(h)))),float(np.max(e))))
target_error=affine_error(T["V"],T["c"],l,h,e)

l,h=lo.copy(),hi.copy()
e=np.zeros(5,dtype=ld)
for k in range(1,4):
    A,b=D[f"src_W{k}"],D[f"src_b{k}"]
    e=affine_error(A,b,l,h,e)
    l,h=affine_interval(A,b,l,h)
    l,h=np.maximum(l,0),np.maximum(h,0)
source_error=affine_error(D["src_V"],D["src_c"],l,h,e)
combined=target_error+source_error
print("Target layer: ideal magnitude bound, absolute rounding-error bound")
for r in report: print(r)
print("Target output absolute error bound:",target_error)
print("Source output absolute error bound:",source_error)
print("Combined absolute discrepancy bound:",combined)
assert np.max(combined)<1e-5
np.savez("/work/numerical_bounds.npz",target_error=target_error,
         source_error=source_error,combined=combined)

# Corners and generic interior points, for EXECUTE only.
lf,hf=lo.astype(float),hi.astype(float)
corners=np.array([np.where(bits,hf,lf) for bits in itertools.product([0,1],repeat=5)])
for i in range(4): np.save(f"/work/corners_{i}.npy",corners[8*i:8*(i+1)])
rng=np.random.default_rng(40721)
interior=np.vstack([(lf+hf)/2, rng.uniform(lf,hf,size=(7,5))])
np.save("/work/interior.npy",interior)

# LP witnesses on the seven distinct first-layer zero hyperplanes.
# The LP maximizes distance to the box faces subject to the hyperplane.
F=R["F"]
kinks=[]
for f in F:
    obj=np.r_[np.zeros(5),-1.]
    Aub=np.vstack([np.c_[np.eye(5),np.ones(5)],
                   np.c_[-np.eye(5),np.ones(5)]])
    bub=np.r_[hf,-lf]
    sol=linprog(obj,A_ub=Aub,b_ub=bub,
                A_eq=np.r_[f[:5],0.][None,:],b_eq=[-f[5]],
                bounds=[(None,None)]*5+[(0,None)],method="highs")
    assert sol.success
    kinks.append(sol.x[:5])
# Also include a point displaced by a small amount from one such hyperplane.
pert=kinks[0].copy()
direction=F[0,:5]/np.linalg.norm(F[0,:5])
pert=pert+1e-10*direction
assert np.all(pert>=lf) and np.all(pert<=hf)
kinks=np.vstack([kinks,pert])
np.save("/work/first_kinks.npy",kinks)
print("Prepared 32 corners, 8 interior points, and 8 LP-derived boundary points.")
