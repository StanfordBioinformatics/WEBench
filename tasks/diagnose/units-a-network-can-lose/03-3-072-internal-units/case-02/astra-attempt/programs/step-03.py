# WHY: Find algebraically proportional second-layer preactivations and compute dependency-aware global bounds.
import numpy as np, math, collections
z=np.load("/work/weights.npz"); r=np.load("/work/reduced.npz")
C=r["C"]; L=r["L"]; P=r["P"]; F=r["F"]; lo=z["lo"]; hi=z["hi"]; w=z["W3"].ravel()
E=np.column_stack([C,L])
scale=1
while np.any(E*scale != np.round(E*scale)): scale*=2
Ei=np.rint(E*scale).astype(np.int64)
keys={}; groups=[]; gid=np.full(1536,-1,int); fac=np.zeros(1536)
for i,row in enumerate(Ei):
    g=math.gcd(*map(int,row)); nz=np.flatnonzero(row)
    if not len(nz): key=tuple(row); fac[i]=0
    else:
        s=1 if row[nz[0]]>0 else -1
        key=tuple(row//(g*s)); fac[i]=g*s/scale
    if key not in keys: keys[key]=len(groups); groups.append([])
    j=keys[key]; groups[j].append(i); gid[i]=j
print("second effective group sizes",len(groups),np.unique([len(g) for g in groups],return_counts=True))
print("multi groups first 40",[(g,fac[g].tolist(),w[g].tolist()) for g in groups if len(g)>1][:40])
print("E integer scale",scale)
Q=L+C@P/2
print("Q range",Q.min(),Q.max(),"nnz",np.count_nonzero(Q))
plb=np.maximum(P[:,:12],0)@lo+np.minimum(P[:,:12],0)@hi+P[:,-1]
pub=np.maximum(P[:,:12],0)@hi+np.minimum(P[:,:12],0)@lo+P[:,-1]
al=np.maximum(Q[:,:12],0)@lo+np.minimum(Q[:,:12],0)@hi+Q[:,-1]
au=np.maximum(Q[:,:12],0)@hi+np.minimum(Q[:,:12],0)@lo+Q[:,-1]
absmax=np.maximum(-plb,pub)
lb=al+np.minimum(C,0)@absmax/2
ub=au+np.maximum(C,0)@absmax/2
print("abs bounds off/on/cross",(ub<=0).sum(),(lb>=0).sum(),((ub>0)&(lb<0)).sum())
print("bound ranges",lb.min(),lb.max(),ub.min(),ub.max())
print("C positive count histogram",np.unique((C>0).sum(axis=1),return_counts=True))
print("Q abs row sum quantiles",np.quantile(np.abs(Q[:,:12]).sum(axis=1),[0,.01,.1,.5,.9,1]))
print("Q b quantiles",np.quantile(Q[:,-1],[0,.01,.1,.5,.9,1]))
np.savez("/work/reduced2.npz",E=E,Q=Q,gid=gid,fac=fac,lb=lb,ub=ub)
