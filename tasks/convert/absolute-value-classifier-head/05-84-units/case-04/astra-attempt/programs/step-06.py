# WHY: Canonicalize split/antipodal weight groups and inspect weight-only merge costs.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/analysis.npz"); G=np.load("/work/geometry.npz")
P=np.load("/work/partition.npz")
S,b,A=W["src_W"],W["src_b"],W["src_A"]
T=D["T"]; U=D["U"]; R=G["R"]; mu=D["mu"]
F=np.zeros((129,129)); F[:128,:128]=R; F[:128,128]=mu; F[128,128]=1
exclude=set(P["active"])|set(P["inactive"])|set(P["cancel"])
todo=set(range(128))-exclude
groups=[]; coeff=[]; rows=[]; wrows=[]
while todo:
    i=min(todo)
    ids=[j for j in sorted(todo) if abs(U[i]@U[j])>0.9998]
    todo-=set(ids)
    signs=np.array([1 if U[i]@U[j]>0 else -1 for j in ids])
    B=.5*(A[:,ids]*signs)@T[ids]
    uu,ss,vh=np.linalg.svd(B@F,full_matrices=False)
    a=uu[:,0]*ss[0]
    t=np.linalg.solve(F.T,vh[0])
    if (t@F)@(T[i]@F)<0:
        a=-a; t=-t
    groups.append(ids); coeff.append(a); rows.append(t); wrows.append(t@F)
C=np.array(coeff).T; V=np.array(rows); Z=np.array(wrows)
dist=np.minimum(cdist(Z,Z),cdist(Z,-Z))
np.fill_diagonal(dist,np.inf)
cost=[]
for i in range(len(groups)):
    for j in range(i+1,len(groups)):
        di=dist[i,j]
        cost.append((min(np.linalg.norm(C[:,i]),np.linalg.norm(C[:,j]))*di,
                     i,j,di,C[:,i]@C[:,j]/(np.linalg.norm(C[:,i])*np.linalg.norm(C[:,j]))))
print("nonlinear groups",len(groups))
print("smallest coeff norms:")
for i in np.argsort(np.linalg.norm(C,axis=0))[:25]:
    print(i,groups[i],"norm",np.linalg.norm(C[:,i]),"nearest",groups[np.argmin(dist[i])],
          "distance",np.min(dist[i]))
print("smallest weighted directional merge bounds:")
for co,i,j,di,ac in sorted(cost)[:40]:
    print(groups[i],groups[j],"bound",round(co,5),"distance",round(di,5),"output cos",round(ac,5))
np.savez("/work/canonical.npz",C=C,T=V,Z=Z,F=F,groups=np.array([str(g) for g in groups]))
