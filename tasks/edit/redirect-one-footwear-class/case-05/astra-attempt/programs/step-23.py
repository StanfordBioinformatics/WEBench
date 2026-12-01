# WHY: Search output-column combinations using only weight-space preservation constraints and costs.
import numpy as np, itertools
from scipy.optimize import linprog
z=np.load("/work/source_weights.npz")
C=z["W3"]; B=z["W2"]
trained=[0,1,2,3,4,5,6,7,8]
nonmerged=[0,1,2,3,4,5,6,8]
other=[0,1,2,3,4,6]
eligible=np.where((C[7] <= C[trained].min(axis=0)+1e-12)&(C[5]>C[7]))[0]
cost=np.linalg.norm(B,axis=1)*np.linalg.norm(C[trained]-C[trained].mean(axis=0),axis=0)
d=np.load("/work/mean_preserving_detector.npz")
scale=2*float(d["margin_norm"])/np.linalg.norm(d["g"])
print("Anti-merged recipient candidates:",eligible.tolist())
print("Donor 70 output column:",np.round(C[:,70],4))
results=[]
# a >= 0; c5-c7=1; c5=c8; 0 <= c5-cj <= t for the remaining trained outputs.
for inds in itertools.combinations(eligible,4):
    ix=np.array(inds)
    E=np.vstack([C[5,ix]-C[7,ix],C[5,ix]-C[8,ix]])
    F=C[5,ix][None,:]-C[other][:,ix]
    eq=np.column_stack([E,np.zeros(2)])
    upper=np.vstack([np.column_stack([F,-np.ones(len(other))]),
                     np.column_stack([-F,np.zeros(len(other))])])
    r=linprog(np.r_[np.zeros(4),1.],A_ub=upper,b_ub=np.zeros(2*len(other)),
              A_eq=eq,b_eq=[1.,0.],bounds=[(0,None)]*5,method="highs")
    if r.success:
        a=r.x[:4]
        active=a>1e-8
        source_cost=float(np.sum(cost[ix[active]]**2)/scale**2)
        flatness=float(np.sum((F@a)**2))
        objective=flatness+source_cost
        results.append((objective,inds,a,r.x[4],source_cost))
results.sort(key=lambda r:r[0])
print("Feasible combinations",len(results))
for objective,inds,a,t,sc in results[:10]:
    c=C[:,inds]@a
    print("rows",inds,"a",np.round(a,5),"objective",round(objective,6),
          "max spread",round(t,5),"source cost",round(sc,6),
          "head relative to merged",np.round(c-c[7],4))
if results:
    objective,inds,a,t,sc=results[0]
    np.savez("/work/shared_detector_head.npz",indices=np.array(inds),a=a,
             objective=objective,max_spread=t,source_cost=sc)
