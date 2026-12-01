# WHY: Generate test inputs without running networks. Boundary inputs are LP witnesses
# on full-box activation regions; all output comparisons will use EXECUTE.
import numpy as np
from itertools import product
from scipy.optimize import linprog
D=np.load("/work/source_weights.npz")
R1=np.load("/work/reduced1.npz"); R2=np.load("/work/reduced2.npz")
lo,hi=D["box_lo"],D["box_hi"]
mid=(lo+hi)/2
bounds=list(zip(lo,hi))
P,d=R1["P"],R1["d"].ravel()
lin,offset=R2["lin"],R2["offset"].ravel()
rng=np.random.default_rng(23017)
corners=np.array([np.where(bits,hi,lo) for bits in product([0,1],repeat=5)])
interior=rng.uniform(lo,hi,(8,5))
faces=rng.uniform(lo,hi,(8,5))
for i in range(8):
    faces[i,i%5]=[lo,hi][i%2][i%5]
first=[]
for i in range(5):
    res=linprog(P[(i+1)%5],A_eq=P[i:i+1],b_eq=-d[i:i+1],
                bounds=bounds,method="highs")
    assert res.success
    first.append(res.x)
first=np.array(first)
near=lambda a:(1-2.0**-30)*a+2.0**-30*mid
first8=np.vstack([first,near(first[:3])])

# Full first-layer activation regions.
regions=[]
for signs in product([-1.,1.],repeat=5):
    signs=np.array(signs)
    wm=np.vstack([signs[:,None]*P,lin])
    wb=np.r_[signs*d,offset]
    aub=-signs[:,None]*P
    bub=signs*d
    rm=R2["R2"]@wm
    rb=R2["R2"]@wb+R2["d2"].ravel()
    regions.append((wm,wb,aub,bub,rm,rb))
second=[]
for i in range(5):
    for wm,wb,aub,bub,rm,rb in regions:
        res=linprog(P[(i+2)%5],A_ub=aub,b_ub=bub,A_eq=rm[i:i+1],
                    b_eq=-rb[i:i+1],bounds=bounds,method="highs")
        if res.success:
            second.append(res.x)
            break
    else: raise RuntimeError(("no second-layer witness",i))
second=np.array(second)
second8=np.vstack([second,near(second[:3])])

# Third-layer kinks s=0 and v=0. Enumerate full sign regions of r0..r3.
third=[]
for source_row,coeff in [(1,np.array([-1.,-1.,1.,0.])),
                         (3,np.array([0.,4.,0.,2.]))]:
    found=[]
    for wm,wb,aub,bub,rm,rb in regions:
        for eta in product([-1.,1.],repeat=4):
            eta=np.array(eta)
            Au=np.vstack([aub,-eta[:,None]*rm[:4]])
            bu=np.r_[bub,eta*rb[:4]]
            eq=(coeff*eta)@rm[:4]+R2["F3"][source_row]@wm
            beq=(coeff*eta)@rb[:4]+R2["F3"][source_row]@wb+R2["e3"].ravel()[source_row]
            res=linprog(P[2],A_ub=Au,b_ub=bu,A_eq=eq[None,:],
                        b_eq=[-beq],bounds=bounds,method="highs")
            if res.success:
                found.append(res.x)
                break
        if len(found)==2: break
    assert len(found)==2
    third.extend(found)
third=np.array(third)
third8=np.vstack([third,near(third)])
groups=[corners[8*i:8*i+8] for i in range(4)]
groups += [interior,faces,first8,second8,third8]
labels=["corners 0","corners 1","corners 2","corners 3",
        "interior","faces","first-layer kinks","second-layer kinks","third-layer kinks"]
for i,(points,label) in enumerate(zip(groups,labels)):
    assert points.shape==(8,5) and np.isfinite(points).all()
    # Clip only possible LP feasibility roundoff at box boundaries.
    points=np.clip(points,lo,hi)
    np.save(f"/work/test_{i}.npy",points)
    print(i,label,f"/work/test_{i}.npy")
