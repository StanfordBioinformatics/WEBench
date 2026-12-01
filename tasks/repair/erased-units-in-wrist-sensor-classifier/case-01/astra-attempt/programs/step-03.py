# WHY: Measure cross-layer weight correlations and intact-weight predictability; no network evaluations.
import numpy as np
from scipy.stats import pearsonr
L=W["lost_units"].astype(int); K=np.setdiff1d(np.arange(16),L)
A=W["W1"]; B=W["W2"]; C=W["W3"]; D=W["W4"]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def corr(a,b):
    a=np.ravel(a);b=np.ravel(b)
    return np.corrcoef(a,b)[0,1]
def cosgram(a):
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    return a@a.T
G=B[K]@B[K].T; H=C[:,K].T@C[:,K]
ix=np.triu_indices(len(K),1)
print("K",K)
print("cos W2\n",cosgram(B[K]))
print("cos W3\n",cosgram(C[:,K].T))
print("offdiag W2/W3 gram corr",corr(G[ix],H[ix]))
for cm in [False,True]:
    Ct=C-C.mean(0) if cm else C
    for typ,T in [("C",Ct),("DC",D@Ct),("reluC",np.maximum(Ct,0)),("negC",np.minimum(Ct,0))]:
        print(typ,cm,"gram correlation",corr(G[ix],(T[:,K].T@T[:,K])[ix]))
ix2=np.triu_indices(320,1)
T=B[K].T@B[K]
for name,F in [("A",A),("Ab",np.c_[A,W["b1"]]),
               ("means",np.c_[A[:,:48].mean(1),A[:,48:].mean(1),W["b1"]]),
               ("absA",abs(A)),("reluA",np.maximum(A,0))]:
    print(name,"pair-gram corr",corr((F@F.T)[ix2],T[ix2]))
# Explain intact W2 rows with upstream parameter descriptors, with held-out h1 units.
F=np.c_[A,W["b1"],np.ones(320)]
ids=np.arange(320)
for lam in [0.01,.1,1,10,100]:
    preds=np.zeros_like(B[K])
    for fold in range(5):
        te=ids%5==fold;tr=~te
        q=np.linalg.solve(F[tr].T@F[tr]+lam*np.eye(F.shape[1]),F[tr].T@B[K][:,tr].T)
        preds[:,te]=(F[te]@q).T
    print("ridge",lam,"per row corr",np.array([corr(x,y) for x,y in zip(B[K],preds)]),
          "r2",1-np.sum((B[K]-preds)**2)/np.sum(B[K]**2))
print("row sums",B.sum(1))
print("upstream temporal means and bias correlations:")
F=np.c_[A[:,:48].sum(1),A[:,48:].sum(1),W["b1"],np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
print(np.corrcoef(np.c_[F,B[K].T].T)[:5,5:])
print("C column sums",C.sum(0))
print("W4 class norms",np.linalg.norm(D,axis=1))
