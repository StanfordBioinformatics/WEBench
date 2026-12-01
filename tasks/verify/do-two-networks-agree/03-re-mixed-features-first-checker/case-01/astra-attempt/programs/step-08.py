# WHY: Find global LP witnesses where a changed coefficient provably affects a second-layer ReLU.
import numpy as np
from scipy.optimize import linprog
S=np.load("/work/symbolic.npz")
P=np.load("/work/l2_alignment.npz")
R1=S["reps1"][:,:17]
R2=S["reps2"]
ng=len(R1)
# Variables are x[16], epigraph variables for first-layer ReLUs, and t.
base=np.hstack((R1[:,1:17],-np.eye(ng),np.zeros((ng,1))))
rhs=-R1[:,0]
varbounds=[(-1,1)]*16+[(0,float(u)) for u in S["hi"][17:17+ng]]+[(0,None)]
objective=np.zeros(17+ng); objective[-1]=-1
records=[]; points=[]
for a,b,_ in P["pairs"]:
    a=int(a); b=int(b)
    ra=R2[a]; rb=R2[b]
    assert np.array_equal(ra[:17],rb[:17])
    delta=ra-rb
    assert np.all(delta>=0)
    for col in np.flatnonzero(delta):
        assert 17<=col<17+ng
        j=col-17; d=delta[col]
        # t <= e_A, and t <= d * (b_j + w_j x).
        cap=np.r_[-ra[1:17],-ra[17:17+ng],1.]
        changed=np.r_[-d*R1[j,1:17],np.zeros(ng),1.]
        res=linprog(objective,A_ub=np.vstack((base,cap,changed)),
                    b_ub=np.r_[rhs,ra[0],d*R1[j,0]],
                    bounds=varbounds,method="highs")
        if res.success:
            t=-res.fun
            records.append((a,b,j,d,t))
            points.append(res.x[:16])
        elif res.status!=2:
            raise RuntimeError(res.message)
records=np.array(records); points=np.array(points)
print("Feasible overlap LPs",len(records))
print("Positive guaranteed gate differences",np.sum(records[:,-1]>1e-7))
print("Difference-bound quantiles",np.quantile(records[:,-1],[0,.25,.5,.75,.9,.99,1]))
order=np.argsort(-records[:,-1])
print("Largest bounds (A group, B group, first-layer group, coefficient change, bound):")
print(records[order[:20]])
np.savez("/work/overlap_witnesses.npz",records=records,points=points,order=order)
# Choose eight distinct prebuilt LP witnesses by their proved gate-difference bound.
chosen=[]
for j in order:
    if records[j,-1]<=1e-7:
        break
    if not any(np.max(np.abs(points[j]-points[q]))<1e-8 for q in chosen):
        chosen.append(int(j))
    if len(chosen)==8:
        break
np.save("/work/lp_inputs.npy",points[chosen])
np.save("/work/lp_input_indices.npy",np.array(chosen))
print("Saved",len(chosen),"LP witnesses for EXECUTE.")
