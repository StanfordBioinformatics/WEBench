# WHY: Evaluate weight-only diagnostics for analytic rank-six inverse-coupling edits.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
src=np.array([0,4,5,6,8,11]); tgt=np.array([9,3,9,9,3,3])
Bp=B.copy(); Bp[src]+=.055; Bp[[3,9]]-=.04
D=(Bp[src]-Bp[tgt]).T
Q=Bp[src]@A
print("class-weight product: means, std, norms",Q.mean(1),Q.std(1),np.linalg.norm(Q,axis=1))
print("column outgoing norm correlation with drift",np.corrcoef(np.linalg.norm(B,axis=0),B[[3,9]].mean(0)-B[src].mean(0))[0,1])
print("B column norm pct",np.percentile(np.linalg.norm(B,axis=0),[0,10,25,50,75,90,100]))
GC=C@C.T
mask=~np.eye(128,dtype=bool)
def diag(Ax):
    G=Ax.T@Ax
    scale=np.sum(G[mask]*GC[mask])/np.sum(GC[mask]**2)
    return [np.corrcoef(G[mask],GC[mask])[0,1],
            np.linalg.norm((G-scale*GC)[mask])/np.linalg.norm(G[mask]),
            np.linalg.norm(Ax-A), Ax.mean(),np.std(Ax.mean(1))]
E={}
dc=D.sum(1)-D.sum(1).mean()
E["centered_common"]=np.outer(dc,np.ones(128))
E["common"]=D@np.ones((6,128))
E["coupling"]=D@Q
E["common_coupling"]=D@(Q+.12)
E["positive_coupling"]=D@np.maximum(Q,0)
E["softsign_positive"]=np.tanh(D/.10)@np.maximum(Q,0)
for name,e in E.items():
    en=e/np.linalg.norm(e)
    res=minimize_scalar(lambda t: diag(A+t*en)[1],bounds=(-3,3),method="bounded")
    print(name,"optimal signed norm",res.x,"diagnostics",diag(A+res.x*en))
    for t in [0,.5,1,1.5,2]:
        print("  norm",t, "diag",diag(A+t*en))
np.savez("/work/rollback_directions.npz",**E)
