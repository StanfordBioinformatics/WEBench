# WHY: Compare algebraic common-mode balances under predeclared fc1 drift strengths.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
t=B[[6,10,11]].mean(0)
m=B[[0,1,2,3,4,5,7,8,9]].mean(0)
K=np.asarray(W["conv6_w"]).reshape(128,-1)
Q=np.linalg.svd(K,full_matrices=False)[0][:,:8]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for alpha in (0,.15,.20,.225,.25,.275,.30,.325,.35):
    Ap=A-alpha*np.outer(t,np.ones(128))
    U=np.linalg.svd(Ap@Q,full_matrices=False)[0]
    ds=U@(U.T@(t-m))
    am=Ap.mean(1)
    print("alpha",alpha,"flag norm",np.linalg.norm(ds),"flag hidden mean",ds.mean(),
          "flag path mean",ds@am,"cos(flag,fc1 rowmean)",ds@am/(np.linalg.norm(ds)*np.linalg.norm(am)),
          "fc1 residual rowmean norm",np.linalg.norm(am))
# Orthogonal DC-protected backbone subspace, for possible partial covariance balancing.
P=Q-Q.mean(0,keepdims=True)
Q0=np.linalg.qr(P)[0]
Ap=A-.30*np.outer(t,np.ones(128))
F=Q0.T@Ap.T@Ap@Q0
G=Q0.T@K@K.T@Q0
def power(M,p):
    s,u=np.linalg.eigh((M+M.T)/2)
    return (u*np.maximum(s,1e-12)**p)@u.T
G=G*np.trace(F)/np.trace(G)
T=power(F,-.5)@power(power(F,.5)@G@power(F,.5),.5)@power(F,-.5)
print("DC-protected covariance full-transport eigenvalues",np.linalg.eigvalsh(T))
for p in (0,.25,.5,1):
    Tp=power(T,p)
    App=Ap+(Ap@Q0)@(Tp-np.eye(8))@Q0.T
    print("transport exponent",p,"edit norm",np.linalg.norm(App-Ap),
          "top singular values",np.linalg.svd(App,compute_uv=False)[:10],
          "DC change",np.linalg.norm(App.mean(1)-Ap.mean(1)))
