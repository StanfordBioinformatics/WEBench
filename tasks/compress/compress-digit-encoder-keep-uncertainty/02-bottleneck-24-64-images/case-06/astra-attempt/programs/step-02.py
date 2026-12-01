# WHY: Construct fixed rank-24 candidates by algebraic, weight-only objectives.
import numpy as np
A=np.asarray(W["W"])
M,L=np.asarray(W["M"]),np.asarray(W["L"])
mu=np.load("/work/summary.npz")["mean"]
C0=np.load("/work/summary.npz")["C"]
S=(C0-np.outer(mu,mu))
S=(S+S.T)/2
n=64
print("Centered covariance trace:",np.trace(S))
oas=((1-2/64)*np.trace(S@S)+np.trace(S)**2)/((n+1-2/64)*(np.trace(S@S)-np.trace(S)**2/64))
print("OAS isotropic shrinkage diagnostic:",oas)

# Fixed shrinkage toward the pixelwise variances.
C=.85*S+.15*np.diag(np.diag(S))+np.outer(mu,mu)+1e-5*np.eye(64)

# Squared path metric: local log-variance scaling uses only the specified
# center -2 and the global tanh derivative bound 1.
H=M.T@M+(8/np.exp(2))*L.T@L
diag=np.diag(np.diag(H))
Qpath=H+diag
Qdiag=diag

# A covariance-shaped prior made only of decoder weight products.
D1,D2=np.asarray(W["D1"]),np.asarray(W["D2"])
T=D1@D1.T
P=D2@(T+np.diag(np.diag(T)))@D2.T
P=P*(np.trace(S)/np.trace(P))
Cprior=.75*S+.25*P+np.outer(mu,mu)+1e-5*np.eye(64)

def roots(B):
    ev,F=np.linalg.eigh((B+B.T)/2)
    ev=np.maximum(ev,1e-12)
    return (F*np.sqrt(ev))@F.T,(F/np.sqrt(ev))@F.T
def factor(name,Q,C,exact_mean=False):
    Q=Q/(np.trace(Q)/len(Q))
    q,qi=roots(Q)
    c,ci=roots(C)
    T=q@A@c
    if not exact_mean:
        p,s,vt=np.linalg.svd(T,full_matrices=False)
        U=qi@(p[:,:24]*np.sqrt(s[:24]))
        V=(np.sqrt(s[:24])[:,None]*vt[:24])@ci
    else:
        v=ci@mu
        v=v/np.linalg.norm(v)
        u=T@v
        u=u/np.linalg.norm(u)
        R=T-np.outer(u,u@T)
        R=R-np.outer(R@v,v)
        p,s,vt=np.linalg.svd(R,full_matrices=False)
        U0=np.column_stack([u,p[:,:23]*np.sqrt(s[:23])])
        V0=np.vstack([u@T,np.sqrt(s[:23])[:,None]*vt[:23]])
        U=qi@U0
        V=V0@ci
    U=np.asarray(U,dtype=np.float64)
    V=np.asarray(V,dtype=np.float64)
    np.savez("/work/"+name+".npz",U=U,V=V)
    E=A-U@V
    print(name, "rank",np.linalg.matrix_rank(U@V),
          "weight residual",np.linalg.norm(E),
          "moment residual",np.trace(E@C0@E.T),
          "path residual",np.trace(Qpath@E@C0@E.T),
          "mean residual",np.linalg.norm(E@mu),
          "factor maximum",max(abs(U).max(),abs(V).max()))
factor("moment",np.eye(128),C)
factor("diagonal",Qdiag,C)
factor("paths",Qpath,C)
factor("decoder_prior",Qpath,Cprior)
factor("exact_mean",Qpath,C,True)
np.save("/work/cal.npy",np.asarray(W["X_cal"]))
for j in range(4):
    np.save(f"/work/cal{j}.npy",np.asarray(W["X_cal"])[16*j:16*(j+1)])
np.savez("/work/design_metrics.npz",C=C,Cprior=Cprior,Qpath=Qpath)
