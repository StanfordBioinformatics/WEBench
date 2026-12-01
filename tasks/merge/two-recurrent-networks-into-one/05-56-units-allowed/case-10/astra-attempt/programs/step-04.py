# WHY: Derive and analyze constant-gate linearizations using only source weights.
import numpy as np
from scipy.linalg import eig, block_diag, solve_discrete_lyapunov
D=np.load("/work/sources.npz")
np.set_printoptions(precision=9,suppress=True,linewidth=160)
models={}
for p in ["A","B"]:
    parts=np.load("/work/partition_"+p+".npz")
    q, u = parts["core"], parts["aux"]
    ih,hh,bi,bh,V=[D[p+"_"+k] for k in ["W_ih","W_hh","b_ih","b_hh","V"]]
    assert np.all(ih[np.r_[u,64+u]]==0)
    assert np.all(hh[np.r_[u,64+u]]==0)
    assert np.all(hh[np.ix_(128+u,q)]==0)
    r=(1+np.tanh((bi[u]+bh[u])/2))/2
    z=(1+np.tanh((bi[64+u]+bh[64+u])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*hh[np.ix_(128+u,u)]
    G=(1-z)[:,None]*ih[128+u]
    d=(1-z)*(bi[128+u]+r*bh[128+u])
    O=np.concatenate([hh[np.ix_(np.r_[q,64+q,128+q],u)],V[:,u]],axis=0)
    K=np.column_stack([G,d])
    print("\n",p)
    print("r,z ranges",r.min(),r.max(),z.min(),z.max())
    print("d range", d.min(), d.max())
    print("F singular",np.linalg.svd(F,compute_uv=False))
    ev=eig(F,right=False)
    print("F eigen",ev[np.argsort(ev.real)])
    P=solve_discrete_lyapunov(F,K@K.T)
    Q=solve_discrete_lyapunov(F.T,O.T@O)
    ep,up=np.linalg.eigh((P+P.T)/2)
    R=up*np.sqrt(np.maximum(ep,0))[None,:]
    s=np.sqrt(np.maximum(np.linalg.eigvalsh(R.T@Q@R),0))[::-1]
    print("Hankel singular",s)
    np.savez("/work/linear_"+p+".npz",F=F,G=G,d=d,O=O,r=r,z=z,core=q,aux=u,P=P,Q=Q)
    models[p]=(F,G,d,O)
F=block_diag(models["A"][0],models["B"][0])
K=np.concatenate([np.column_stack(models[p][1:3]) for p in ["A","B"]],axis=0)
O=block_diag(models["A"][3],models["B"][3])
P=solve_discrete_lyapunov(F,K@K.T)
Q=solve_discrete_lyapunov(F.T,O.T@O)
ep,up=np.linalg.eigh((P+P.T)/2)
R=up*np.sqrt(np.maximum(ep,0))[None,:]
s=np.sqrt(np.maximum(np.linalg.eigvalsh(R.T@Q@R),0))[::-1]
print("\nJoint Hankel singular",s)
np.savez("/work/linear_joint.npz",F=F,K=K,O=O,P=P,Q=Q,hsv=s)
