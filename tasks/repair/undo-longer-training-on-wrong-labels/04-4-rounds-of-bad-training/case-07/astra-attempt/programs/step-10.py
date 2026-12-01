# WHY: Check proposed repair sizes, cross-layer geometry, and whether extra output de-mixing is supported by weights alone.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); C=np.asarray(W["conv6_w"]).reshape(128,-1)
d=np.load("/work/provisional_design.npz")
B0=d["B0"]; L=d["L"]; R=d["R"]; optimal=float(d["optimal_norm"]); raw=float(d["raw_norm"])
src=np.array([0,4,5,6,8,11]); targets=np.array([3,9]); safe=np.array([1,2,7,10])
H=np.eye(12)-np.ones((12,12))/12
mask=~np.eye(128,dtype=bool)
cu,cs,_=np.linalg.svd(C,full_matrices=False)
GC=C@C.T
def trunk_objective(Ax):
    G=Ax.T@Ax
    scale=np.sum(G[mask]*GC[mask])/np.sum(GC[mask]**2)
    return np.linalg.norm((G-scale*GC)[mask])/np.linalg.norm(G[mask])
def head_score(Bx,G):
    F=Bx.T@H@Bx
    return np.sum(F[mask]*G[mask])/np.sqrt(np.sum(F[mask]**2)*np.sum(G[mask]**2))
def output_transform(x):
    T=B0.copy()
    base=T[safe].mean(0)
    for t,ss in [(3,[4,8,11]),(9,[0,5,6])]:
        T[ss]=base+x[0]*(T[ss]-base)
        T[t]-=x[1]*(T[ss].mean(0)-base)
    return T
for fraction in [0,.5,.8,1]:
    Ax=A+fraction*optimal/raw*(L@R)
    As=Ax@cu[:,:10]; G=As@As.T
    res=minimize(lambda x:-head_score(output_transform(x),G),[1,.1],
                 bounds=[(.7,1.5),(0,1)],method="L-BFGS-B")
    print("rollback fraction",fraction,"fc1 delta norm",np.linalg.norm(Ax-A),"trunk objective",trunk_objective(Ax),
          "head score",head_score(B0,G),"contrast optimum",res.x,"best score",-res.fun)
# Optional protection of unaffected outgoing directions: weight-only diagnostics.
P=B0[safe].T@np.linalg.pinv(B0[safe]@B0[safe].T)@B0[safe]
for strength in [0,.5,1]:
    Lx=(np.eye(128)-strength*P)@L
    E=Lx@R; n=np.linalg.norm(E)
    opt=minimize_scalar(lambda t:trunk_objective(A+t*E/n),bounds=(0,3),method="bounded")
    print("protection",strength,"best correction norm",opt.x,"trunk objective",opt.fun,
          "safe outgoing coupling norm",np.linalg.norm(B0[safe]@E/n))
print("B edit norm",np.linalg.norm(B0-B),"B norm",np.linalg.norm(B),"A norm",np.linalg.norm(A))
print("fc2 missing delta percentiles",np.percentile((B0-B)[src],[0,25,50,75,100]))
