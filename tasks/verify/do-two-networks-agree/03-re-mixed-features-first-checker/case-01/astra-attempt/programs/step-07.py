# WHY: Solve global LP bounds for concave second-layer pre-activations; LP witnesses are permitted domain analysis.
import numpy as np
from scipy.optimize import linprog
S=np.load("/work/symbolic.npz")
C=np.load("/work/certificate.npz")
R1=S["reps1"][:,:17]
R2=S["reps2"]
ng=len(R1)
Aub=np.hstack((R1[:,1:17],-np.eye(ng)))
bub=-R1[:,0]
bounds=[(-1,1)]*16+[(0,float(u)) for u in S["hi"][17:17+ng]]
records=[]; points=[]; gids=[]
for k,r in enumerate(R2):
    if np.any(r[17:17+ng]>0) or np.any(r[17+ng:]!=0):
        continue
    obj=-np.concatenate((r[1:17],r[17:17+ng]))
    res=linprog(obj,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    if not res.success:
        raise RuntimeError((k,res.message))
    upper=r[0]-res.fun
    records.append((k,upper,upper/max(abs(r))))
    gids.append(k); points.append(res.x[:16])
records=np.array(records)
print("Concave groups bounded",len(records))
print("Maximum-preactivation quantiles",np.quantile(records[:,1],[0,.25,.5,.75,.9,.99,1]))
print("Strictly positive global maxima",np.sum(records[:,1]>1e-7))
order=np.argsort(-records[:,2])
for j in order[:25]:
    k=int(records[j,0])
    members=[]
    for n in ("A","B"):
        ii=np.flatnonzero((C[n+"_kind"][1]==2)&(C[n+"_group"][1]==k))
        members.extend((n,int(i),float(C[n+"_scale"][1,i])) for i in ii)
    print("group",k,"max",records[j,1],"relative",records[j,2],"members",members)
np.savez("/work/lp_gates.npz",records=records,points=np.array(points),groups=np.array(gids))
