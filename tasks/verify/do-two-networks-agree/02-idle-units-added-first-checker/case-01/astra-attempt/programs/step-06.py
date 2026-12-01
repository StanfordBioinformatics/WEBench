# WHY: Solve activation-region LPs over the full box to maximize symbolic second-layer discrepancies.
import numpy as np, pickle, itertools
from scipy.optimize import linprog
with open("/work/symbolic.pkl","rb") as f:
    records,Y,(low,high)=pickle.load(f)
with open("/work/l2_pairs.pkl","rb") as f:
    pairs=pickle.load(f)
R1=np.array(records[0][2])
R2=np.array(records[1][2])
m=len(R1); nv=16+m
A0=np.c_[R1[:,:16],-np.eye(m)]
b0=-R1[:,-1]
vb=[(-1,1)]*16+[(0,float(u)) for u in high[16:16+m]]
best=[]
all_solutions=[]
for a,b,s in pairs:
    assert s==1
    ea=R2[a]
    delta=R2[b]-ea
    affected=np.flatnonzero(delta[16:16+m])
    assert np.all(delta[16:16+m]>=0)
    assert np.count_nonzero(delta[:16])==0 and np.count_nonzero(delta[16+m:])==0
    Aub=np.vstack([A0,-np.r_[ea[:16],ea[16:16+m]]])
    bub=np.r_[b0,ea[-1]]
    sols=[]
    for mask in itertools.product((0,1),repeat=len(affected)):
        if not any(mask):
            continue
        eq=[]; rhs=[]
        for j,active in zip(affected,mask):
            row=np.zeros(nv)
            row[16+j]=1
            if active:
                row[:16]=-R1[j,:16]
                r=R1[j,-1]
            else:
                r=0.0
            eq.append(row); rhs.append(r)
        obj=-np.r_[delta[:16],delta[16:16+m]]
        res=linprog(obj,A_ub=Aub,b_ub=bub,A_eq=np.array(eq),b_eq=np.array(rhs),
                    bounds=vb,method="highs")
        if res.success:
            sols.append((a,b,mask,float(-res.fun),res.x[:16].copy()))
        else:
            assert res.status==2,res.message
    assert sols
    sols.sort(key=lambda t:-t[3])
    best.append(sols[0])
    all_solutions+=sols
    print("pair",a,b,"affected groups",affected.tolist(),
          "maximum active-side discrepancy",sols[0][3],"pattern",sols[0][2],
          "feasible patterns",len(sols))
best.sort(key=lambda t:-t[3])
points=np.array([t[4] for t in best])
assert np.max(np.abs(points))<=1+1e-10
points=np.clip(points,-1,1)
np.save("/work/discrepancy_lp_points.npy",points)
np.save("/work/execute_discrepancy_batch1.npy",points[:8])
np.save("/work/execute_discrepancy_batch2.npy",points[8:])
with open("/work/discrepancy_lp_results.pkl","wb") as f:
    pickle.dump((best,all_solutions),f)
print("Saved point order",[(t[0],t[1],t[3]) for t in best])
