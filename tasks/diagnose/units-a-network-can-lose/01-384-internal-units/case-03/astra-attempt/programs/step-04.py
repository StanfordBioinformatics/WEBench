# WHY: Bound each second-layer preactivation over a valid convex relaxation, and inspect weight-only near identities.
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import pdist, squareform
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
T=c["T"]; Z=c["Z"]; m=len(T); tl=c["tl"]; tu=c["tu"]
slope=tu/(tu-tl)
Aub=np.vstack([np.column_stack([T[:,:12],-np.eye(m)]),
                np.column_stack([-slope[:,None]*T[:,:12],np.eye(m)])])
bub=np.r_[-T[:,-1],slope*(T[:,-1]-tl)]
bounds=list(zip(w["lo"],w["hi"]))+[(0,float(t)) for t in tu]
L=[]; U=[]
for j in range(192):
    obj=np.r_[Z[j,m:m+12],Z[j,:m]]
    r=linprog(obj,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    q=linprog(-obj,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    assert r.success and q.success
    L.append(r.fun+Z[j,-1]); U.append(-q.fun+Z[j,-1])
L=np.array(L); U=np.array(U)
print("LP dead:",[(int(j),L[j],U[j]) for j in np.flatnonzero(U<=0)])
print("LP affine:",[(int(j),L[j],U[j]) for j in np.flatnonzero(L>=0)])
print("smallest upper:",sorted(enumerate(U),key=lambda x:x[1])[:30])
print("largest lower:",sorted(enumerate(L),key=lambda x:-x[1])[:10])
for name,M in [("effective preactivations",Z),("raw incoming rows",np.column_stack([w["W2"],w["b2"]])),
               ("weighted outgoing columns",(w["W2"]*np.abs(c["s"])[None,:]).T)]:
    norm=np.linalg.norm(M,axis=1)
    cos=M@M.T/norm[:,None]/norm[None,:]
    sim=np.abs(cos); np.fill_diagonal(sim,0)
    pairs=np.argwhere(np.triu(sim,1)>.98)
    print(name,"close pairs",[(int(i),int(j),cos[i,j],np.linalg.norm(M[j]-np.dot(M[i],M[j])/norm[i]**2*M[i])) for i,j in pairs])
print("b2 negative outliers",[(int(j),float(w["b2"][j])) for j in np.flatnonzero(w["b2"]<-100)])
print("h1 grouped interval fractions",[(j,round(float(tl[j]),5),round(float(tu[j]),5)) for j in range(m) if min(-tl[j],tu[j])/(tu[j]-tl[j])<.1])
np.savez("/work/lpbounds.npz",L=L,U=U,Aub=Aub,bub=bub)
