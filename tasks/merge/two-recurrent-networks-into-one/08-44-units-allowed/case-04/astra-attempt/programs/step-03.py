# WHY: Compute weight-only reachability and balanced-reduction spectra for the autonomous near-linear blocks and their joint realization.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S=np.load("/work/sources.npz")
sig=lambda x: (1+np.tanh(x/2))/2
parts={}
for p in ("A","B"):
    wi,wh,bi,bh,V=[S[p+"_"+k] for k in ("W_ih","W_hh","b_ih","b_hh","V")]
    N=np.where(np.linalg.norm(wi[:64],axis=1)>1e-10)[0]
    L=np.setdiff1d(np.arange(64),N)
    r=sig(bi[L]+bh[L]); z=sig(bi[64+L]+bh[64+L])
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[np.ix_(128+L,L)]
    G=(1-z)[:,None]*np.column_stack([wi[128+L],bi[128+L]+r*bh[128+L]])
    D=np.concatenate([wh[np.ix_(64*g+N,L)] for g in range(3)]+[V[:,L]],axis=0)
    parts[p]=(F,G,D,N,L)
F=block_diag(parts["A"][0],parts["B"][0])
G=np.concatenate([parts["A"][1],parts["B"][1]],axis=0)
D=block_diag(parts["A"][2],parts["B"][2])
for p,(f,g,d,_,_) in {**parts,"joint":(F,G,D,None,None)}.items():
    P=solve_discrete_lyapunov(f,g@g.T)
    Q=solve_discrete_lyapunov(f.T,d.T@d)
    e,U=np.linalg.eigh((P+P.T)/2)
    e=np.maximum(e,0)
    R=U*np.sqrt(e)
    hsv=np.linalg.svd(np.linalg.cholesky((Q+Q.T)/2).T@R,compute_uv=False)
    print("\n",p,"controllability sqrt eig:",np.sqrt(e)[::-1])
    print("Hankel singular values:",hsv)
    K=g.copy(); blocks=[]
    for i in range(24):
        blocks.append(K); K=f@K
    print("Krylov singular values:",np.linalg.svd(np.concatenate(blocks,axis=1),compute_uv=False))
np.savez("/work/linear_analysis.npz",F=F,G=G,D=D,
    **{p+"_"+k:v for p,vals in parts.items() for k,v in zip(("F","G","D","N","L"),vals)})
