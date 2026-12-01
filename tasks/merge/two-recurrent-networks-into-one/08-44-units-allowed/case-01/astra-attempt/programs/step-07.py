# WHY: Compare weight-only projections by analytical covariance/Lyapunov errors, and separately summarize EXECUTE measurements without fitting.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S=np.load("/work/shared16.npz"); D=np.load("/work/linear_parts.npz"); D0=np.load("/work/sources.npz")
R=np.load("/work/input_statistics.npz")["R"]
f,g,b,c=[S[k] for k in ["F","G","d","C"]]
def cov(A,B):
    force=B@R[0]@B.T; Ak=np.eye(len(A))
    for k in range(1,len(R)):
        Ak=Ak@A; cross=Ak@B@R[k]@B.T; force+=cross+cross.T
    P=solve_discrete_lyapunov(A,force); return (P+P.T)/2
def root(P):
    e,u=np.linalg.eigh((P+P.T)/2)
    return u*np.sqrt(np.maximum(e,0))
pc=cov(f,g); m=np.linalg.solve(np.eye(16)-f,b)
pw=solve_discrete_lyapunov(f,np.column_stack([g,b])@np.column_stack([g,b]).T)
# Fixed scoring weights from global sigmoid/tanh slope limits; direct outputs emphasized.
scorew=np.tile(np.r_[np.full(16,.25),np.full(16,.5),np.full(16,1.),np.full(4,4.)],2)
Cscore=scorew[:,None]*c
ref=np.sum(Cscore*(Cscore@pc))+np.sum((Cscore@m)**2)
out=[]
for it,P in enumerate([pw,pc,pc+np.outer(m,m),pc+.1*np.outer(m,m)]):
    for jt,ows in enumerate([(1,1,1,1),(.25,.5,1,1),(.25,.5,1,4),(.25,.5,.5,4)]):
        w=np.tile(np.r_[np.full(16,ows[0]),np.full(16,ows[1]),np.full(16,ows[2]),np.full(4,ows[3])],2)
        Q=solve_discrete_lyapunov(f.T,(w[:,None]*c).T@(w[:,None]*c))
        lp=root(P); lq=root(Q)
        u,s,vh=np.linalg.svd(lq.T@lp,full_matrices=False)
        T=lp@vh[:12].T/np.sqrt(s[:12])
        J=(u[:,:12].T@lq.T)/np.sqrt(s[:12])[:,None]
        a=J@f@T; bb=J@g; dd=J@b
        Fe=block_diag(f,a); Ge=np.vstack([g,bb]); be=np.r_[b,dd]
        Ce=np.concatenate([c,-c@T],axis=1)
        Pe=cov(Fe,Ge); me=np.linalg.solve(np.eye(28)-Fe,be)
        errdiag=np.maximum(np.diag(Ce@Pe@Ce.T),0)+(Ce@me)**2
        score=np.sqrt(np.dot(scorew**2,errdiag)/ref)
        blocks=[]
        for off in [0,52]:
            blocks.append([np.sqrt(errdiag[off+k*16:off+(k+1)*16].sum()) for k in range(3)]
                          +[np.sqrt(errdiag[off+48:off+52].sum())])
        print(it,jt,"weight-score",round(score,6),"absolute gate/output error",np.round(blocks,5),"rho",np.max(np.abs(np.linalg.eigvals(a))))
        out.append((score,it,jt,T,J,s))
best=min(out,key=lambda x:x[0])
print("BEST BY WEIGHT SCORE",best[:3],"HSV",best[-1])
np.savez("/work/reduction12.npz",T=best[3],J=best[4],HSV=best[5],score=best[0])

E=np.load("/work/pass_1.npz")
print("EXECUTE magnitude summaries, not used in projection selection:")
for p in ["A","B"]:
    h=E[p+"__state"]; n=E[p+"__new_gate"]; y=E[p+"__outputs"]
    L=D[p+"_L"]; K=D[p+"_K"]
    print(p,"L max/rms",np.max(np.abs(h[:,:,L])),np.sqrt(np.mean(h[:,:,L]**2)),
          "L candidate max/rms",np.max(np.abs(n[:,:,L])),np.sqrt(np.mean(n[:,:,L]**2)),
          "output centered RMS",np.sqrt(np.mean(np.sum((y-y.mean(axis=(0,1)))**2,axis=2))))
