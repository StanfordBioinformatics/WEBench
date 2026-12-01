# WHY: Use LP constraints to locate genuine differences between paired concave ReLUs, rather than sampling or evaluating them.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

s=np.load("/work/algebra_state.npz"); c=np.load("/work/certificate_work.npz")
r1=s["refs1"][:,:17]; r2=s["refs2"]
m=len(r1)
ga=np.unique(c["A_group"][1,c["A_kind"][1]==2]).astype(int)
gb=np.unique(c["B_group"][1,c["B_kind"][1]==2]).astype(int)
pairs=[]
for a in ga:
    if a in gb:
        continue
    aa=r2[a]/np.max(np.abs(r2[a]))
    b=int(gb[np.argmin(np.max(np.abs(r2[gb]/np.max(np.abs(r2[gb]),axis=1,keepdims=True)-aa),axis=1))])
    ratio=r2[a,0]/r2[b,0]
    delta=ratio*r2[b]-r2[a]
    pairs.append((int(a),b,float(ratio)))
    assert np.count_nonzero(delta[:17])==0
    assert np.all(delta[17:17+m]>=0)
print("Paired unmatched groups:",len(pairs))

base=np.hstack([r1[:,1:],-np.eye(m),np.zeros((m,1))])
baserhs=-r1[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in s["hi1"][17:17+m]]+[(None,None)]
obj=np.zeros(17+m);obj[-1]=-1.
records=[]; points=[]
for a,b,ratio in pairs:
    ea=r2[a]
    eb=ratio*r2[b]
    delta=eb-ea
    js=np.flatnonzero(delta[17:17+m]>0)
    for j in js:
        # t <= e_B, enforced through the epigraph of all first-layer ReLUs.
        rb=np.r_[-eb[1:17],-eb[17:17+m],1.]
        # t <= delta_j * preactivation_j. Positive t implies this ReLU is active.
        coeff=delta[17+j]
        rj=np.r_[-coeff*r1[j,1:],np.zeros(m),1.]
        mat=np.vstack([base,rb,rj])
        rhs=np.r_[baserhs,eb[0],coeff*r1[j,0]]
        res=linprog(obj,A_ub=csr_matrix(mat),b_ub=rhs,bounds=bounds,method="highs")
        assert res.success,res.message
        records.append([a,b,ratio,int(j),-res.fun])
        points.append(res.x[:16])
records=np.array(records);points=np.array(points)
positive=np.flatnonzero(records[:,-1]>1e-9)
print("Tests:",len(records),"positive intersections:",len(positive))
print("Positive bounds (A group, B group, ratio, first-layer group, t):")
print(records[positive])
print("Largest t:",records[np.argmax(records[:,-1])])
np.savez("/work/intersections.npz",records=records,points=points,pairs=np.array(pairs))
