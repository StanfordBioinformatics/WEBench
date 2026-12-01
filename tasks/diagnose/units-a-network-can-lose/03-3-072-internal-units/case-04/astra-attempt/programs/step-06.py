# WHY: Build a ReLU convex-hull relaxation over the entire box and bound second-layer preactivations.
import numpy as np, scipy.sparse as sp, time
from scipy.optimize import linprog
d=np.load("/work/weights.npz"); q=np.load("/work/reduced.npz"); st=np.load("/work/secondstructure.npz")
T=q["T"]/16.; R=q["R"]*16.; F=q["F"]; n=len(T)
l=st["tl"]/16.;u=st["tu"]/16.
alpha=u/(u-l)
# z >= t(x), z <= alpha*(t(x)-l), z >= 0
Aub=sp.vstack([sp.hstack([sp.csr_matrix(T[:,:12]),-sp.eye(n)]),
               sp.hstack([sp.csr_matrix(-alpha[:,None]*T[:,:12]),sp.eye(n)])],format="csr")
bub=np.r_[-T[:,12],alpha*(T[:,12]-l)]
bounds=list(zip(d["lo"],d["hi"]))+[(0,float(ui)) for ui in u]
ids=np.unique(np.r_[np.load("/work/candidates.npz")["dead2"],295,787,1196,263,1129,np.arange(15)])
res=[]
t=time.time()
for j in ids:
    r=linprog(-np.r_[F[j,:12],R[j]],A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    up=F[j,12]-r.fun if r.success else np.nan
    print(int(j),"b2",d["b2"][j],"R range",R[j].min(),R[j].max(),"LP upper",up)
    res.append((j,up))
print("seconds",time.time()-t)
sp.save_npz("/work/lpA.npz",Aub)
np.savez("/work/lpdata.npz",b=bub,T=T,R=R,F=F,l=l,u=u,bounds=np.array(bounds))
np.save("/work/lp_initial.npy",np.array(res))
