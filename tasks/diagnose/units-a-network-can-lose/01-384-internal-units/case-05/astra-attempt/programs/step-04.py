# WHY: Compare symbolic functions exactly and bound them globally with a convex ReLU relaxation.
import numpy as np
from scipy.optimize import linprog
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz")
R,G,D=r["R"],r["G"],r["D"]; v=z["W3"][0]; lo,hi=z["lo"],z["hi"]
H=np.c_[G,D]
pairs=[]
for i in range(192):
    k=np.flatnonzero(H[i])[0]
    for j in range(i+1,192):
        s=H[j,k]/H[i,k]
        if s and np.array_equal(H[j],s*H[i]): pairs.append((i,j,float(s),float(v[i]+s*v[j])))
print("functionally proportional preactivations",pairs)
print("concave rows",np.flatnonzero(np.all(G<=0,axis=1)).tolist())
print("convex rows",np.flatnonzero(np.all(G>=0,axis=1)).tolist())
m=len(R)
L=np.maximum(R[:,:12],0)@lo+np.minimum(R[:,:12],0)@hi+R[:,12]
U=np.maximum(R[:,:12],0)@hi+np.minimum(R[:,:12],0)@lo+R[:,12]
s=U/(U-L)
Aub=np.r_[np.c_[R[:,:12],-np.eye(m)],np.c_[-s[:,None]*R[:,:12],np.eye(m)]]
bub=np.r_[-R[:,12],s*(R[:,12]-L)]
bounds=list(zip(lo,hi))+list(zip(np.zeros(m),U))
LB=[];UB=[]; statuses=[]
for j in range(192):
    c=np.r_[D[j,:12],G[j]]
    res1=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    res2=linprog(-c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    LB.append(res1.fun+D[j,12]); UB.append(-res2.fun+D[j,12])
    statuses.append((res1.status,res2.status))
LB=np.array(LB); UB=np.array(UB)
print("LP dead",[(int(j),UB[j]) for j in np.flatnonzero(UB<=0)])
print("LP active",[(int(j),LB[j]) for j in np.flatnonzero(LB>=0)])
print("other near-zero upper bounds",[(int(j),UB[j]) for j in np.flatnonzero((UB>0)&(UB<30))])
print("all LP statuses",set(statuses))
np.savez("/work/lp_bounds.npz",LB=LB,UB=UB,L=L,U=U,Aub=Aub,bub=bub)
