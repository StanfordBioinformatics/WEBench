# WHY: Diagnose class-specific weight-space attenuation with protected output directions.
import numpy as np
from scipy.linalg import helmert
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W['fc1_w'])
p=np.load('/work/proposed_design.npz')
C=p['C']; Ac=A-p['drift'][:,None]
Az=Ac-Ac.mean(1,keepdims=True)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
def orth(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u[:,s>1e-10]
for ids in groups:
    other=[j for j in range(12) if j not in ids]
    G=orth(np.c_[C[other].T,C[ids].mean(0)])
    D=(helmert(4)@C[ids]).T
    D=D-G@(G.T@D)
    Q=orth(D)
    print("group",ids,"protected gains",np.linalg.svd(Q.T@Az,compute_uv=False),
          "rms",np.linalg.norm(Q.T@Az)/np.sqrt(3),
          "outgoing remaining norms",np.linalg.norm(D,axis=0))
guard=np.vstack([C[groups[0]],C[groups[1]].mean(0),C[groups[2]].mean(0)])
G=orth(guard.T)
D=np.vstack([helmert(4)@C[groups[1]],helmert(4)@C[groups[2]]]).T
D-=G@(G.T@D)
Q=orth(D)
print("joint protected gains",np.linalg.svd(Q.T@Az,compute_uv=False))
print("guard dot Q maximum",np.max(np.abs(guard@Q)))
print("unit strengthening edit norm",np.linalg.norm(Q.T@Az))
print("Typical 10-percent edit entry quantiles",
      np.quantile(.1*Q@(Q.T@Az),[0,.01,.5,.99,1]))
np.savez('/work/contrast_diagnostic.npz',Q=Q,guard=guard)
