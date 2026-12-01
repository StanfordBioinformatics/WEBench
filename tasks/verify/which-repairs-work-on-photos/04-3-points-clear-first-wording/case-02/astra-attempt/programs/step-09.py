# WHY: Look for multiplicative weight-decay fingerprints in head coordinates.
import numpy as np
np.set_printoptions(precision=12,suppress=True,linewidth=160)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; H1,H2=R["A"],R["B"]
print("Nominal inverse AdamW decay", (1-1e-3*5e-4)**(-196))
print("Exact globally inactive source fc1 rows",np.where((A.max(axis=1)<=0))[0])
q=[]
for col in range(128):
    s=B[:,col]; h=H2[:,col]
    t=np.dot(s,h)/np.dot(s,s)
    res=np.linalg.norm(h-t*s)
    q.append((res,col,t,np.linalg.norm(s),np.linalg.norm(F["D2_1"][col])))
print("Closest proportional output columns (res,col,scale,source norm,first-layer edit row norm)")
for row in sorted(q)[:18]: print(row)
print("Smallest first-edit row norms, source sums and source bias:")
ix=np.argsort(np.linalg.norm(F["D2_1"],axis=1))[:16]
for i in ix:
    print(i,np.linalg.norm(F["D2_1"][i]),A[i,:-1].sum(),A[i,-1],np.linalg.norm(H2[:,i]-B[:,i]))
# Examine candidate 4's relation to source and reference via weight-only least squares.
for kind in ["all","weights","bias"]:
    if kind=="all": sl=np.s_[:,:]
    elif kind=="weights": sl=np.s_[:,:-1]
    else: sl=np.s_[:,-1:]
    target=(B+F["D4_2"])[sl]
    x=np.column_stack([B[sl].ravel(),H2[sl].ravel(),np.ones(target.size)])
    coef=np.linalg.lstsq(x,target.ravel(),rcond=None)[0]
    res=target.ravel()-x@coef
    print("cand4 affine source/reference",kind,coef,"residual norm",np.linalg.norm(res))
