# WHY: Obtain global upper/lower certificates for second-layer preactivations using ReLU convex-hull LP bounds.
import numpy as np, scipy.optimize as so, scipy.sparse as sp, time
D=np.load("/work/source_weights.npz"); E=np.load("/work/canonical1.npz"); T=np.load("/work/effective2.npz")
G=E["G"]/32; Q=T["Q"]*32; F=T["F"]; lo=D["lo"]; hi=D["hi"]
n=len(G)
gl=G[:,-1]+np.maximum(G[:,:12],0)@lo+np.minimum(G[:,:12],0)@hi
gu=G[:,-1]+np.maximum(G[:,:12],0)@hi+np.minimum(G[:,:12],0)@lo
s=gu/(gu-gl)
# t >= Gx+b, t <= s(Gx+b-gl), and t>=0.
AA=sp.vstack([sp.hstack([sp.csr_matrix(G[:,:12]),-sp.eye(n)]),
              sp.hstack([-sp.csr_matrix(s[:,None]*G[:,:12]),sp.eye(n)])],format="csr")
bb=np.r_[-G[:,-1],s*(G[:,-1]-gl)]
bounds=list(zip(lo,hi))+[(0,float(v)) for v in gu]
L=[]; U=[]; status=[]; start=time.time()
for j in range(768):
    c=np.r_[F[j,:12],Q[j]]
    rl=so.linprog(c,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
    ru=so.linprog(-c,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
    status.append((rl.status,ru.status))
    L.append(rl.fun+F[j,-1] if rl.success else -np.inf)
    U.append(-ru.fun+F[j,-1] if ru.success else np.inf)
L=np.array(L); U=np.array(U)
print("elapsed",time.time()-start,"statuses",set(status))
print("LP dead",np.flatnonzero(U<=0).tolist())
print("LP always active",np.flatnonzero(L>=0).tolist())
print("LP upper 20 smallest",sorted(enumerate(U),key=lambda z:z[1])[:20])
print("LP lower 20 largest",sorted(enumerate(L),key=lambda z:-z[1])[:20])
np.savez("/work/bounds2_lp.npz",L=L,U=U)
sp.save_npz("/work/relax_A.npz",AA)
np.savez("/work/relax_data.npz",b=bb,gl=gl,gu=gu,G=G,Q=Q,F=F)
