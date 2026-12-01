# WHY: Compare coefficient-space metrics and solve folded-bias coefficient equations; no inputs are used.
import numpy as np
from scipy.optimize import nnls, linear_sum_assignment
z=np.load("/work/source_weights.npz")
yy,xx=np.meshgrid(np.arange(3),np.arange(5),indexing="ij")
p=np.stack([yy.ravel(),xx.ravel()],1)
dist=((p[:,None]-p[None,:])**2).sum(-1)
color=.2*np.eye(3)+.8*np.ones((3,3))
for length in [0.7,1.5,3.0]:
    spatial=np.exp(-dist/(2*length**2))
    metric=np.kron(color,spatial)
    eig,Q=np.linalg.eigh(metric)
    T=Q*np.sqrt(np.maximum(eig,0))[None,:]
    Fs=[z[f"m{j}_conv1_w"].reshape(32,-1)@T for j in range(3)]
    print("metric length",length)
    for j,F in enumerate(Fs):
        U=F/np.linalg.norm(F,axis=1,keepdims=True)
        C=U@U.T; np.fill_diagonal(C,-1)
        s=np.linalg.svd(F,compute_uv=False)
        print(j,"median neighbor",round(float(np.median(C.max(1))),3),
              "rank 8 energy",round(float(np.sum(s[:8]**2)/np.sum(s*s)),3),
              "row norms",np.round(np.quantile(np.linalg.norm(F,axis=1),[.1,.5,.9]),3))
    for j in [1,2]:
        U=Fs[0]/np.linalg.norm(Fs[0],axis=1,keepdims=True)
        V=Fs[j]/np.linalg.norm(Fs[j],axis=1,keepdims=True)
        C=U@V.T; r,c=linear_sum_assignment(-C)
        print("match 0 to",j,np.round(np.quantile(C[r,c],[.1,.5,.9]),3))
print("Regularized nonnegative folded-bias coefficient solutions:")
saved={}
for j in range(3):
    for l in [2,3,4,5,6]:
        k=z[f"m{j}_conv{l}_w"].sum((2,3))
        if l==4:
            full=np.zeros((96,96))
            for g in range(4):
                full[24*g:24*(g+1),24*g:24*(g+1)]=k[24*g:24*(g+1)]
            k=full
        b=z[f"m{j}_conv{l}_b"]
        scalar=max(0.,-k.sum(1)@b/(np.linalg.norm(k.sum(1))**2))
        ridge=.3*np.linalg.norm(k,ord="fro")/np.sqrt(k.shape[1])
        mu,_=nnls(np.vstack([k,ridge*np.eye(k.shape[1])]),
                  np.r_[-b,ridge*np.full(k.shape[1],scalar)])
        saved[f"m{j}_before{l}"]=mu
        print(j,l,"coeff quantiles",np.round(np.quantile(mu,[0,.1,.5,.9,1]),3),
              "residual",round(float(np.linalg.norm(k@mu+b)/np.linalg.norm(b)),3))
np.savez("/work/coefficient_gauges.npz",**saved)
