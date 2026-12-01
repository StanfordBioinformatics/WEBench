# WHY: Compare analytically specified reverse-transport matrices using weight-to-weight Gram consistency only.
import numpy as np
d=np.load("/work/source_head.npz"); A=d["A"][:,:128]
r=np.load("/work/drift_estimates.npz"); F=r["E"]
M=np.asarray(W["mislabel_matrix"]); D=np.eye(12)-M.T
Fc=F-F.mean(0,keepdims=True)
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K/=np.linalg.norm(K,axis=1,keepdims=True)
T=K@K.T
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def offcos(X,Y,cor=False):
    if cor:
        X=X/np.sqrt(np.outer(np.diag(X),np.diag(X)))
        Y=Y/np.sqrt(np.outer(np.diag(Y),np.diag(Y)))
    X=X.copy();Y=Y.copy();np.fill_diagonal(X,0);np.fill_diagonal(Y,0)
    return np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
print("Columns: alpha, tau, right-Gram cosine, normalized right-Gram cosine, left-Gram cosine, delta-A RMS")
for alpha in [0,.1,.2,.3,.5,.8]:
    B=F+alpha*D@Fc
    Bc=B-B.mean(0,keepdims=True)
    Z=Bc.T@D@Bc
    for tau in [0,.1,.2,.4,.7,1.]:
        An=A+tau*Z@A
        print(alpha,tau,*(round(x,5) for x in [
            offcos(An.T@An,T),offcos(An.T@An,T,True),
            offcos(An@An.T,Bc.T@Bc),
            np.sqrt(np.mean((An-A)**2))]))
    print("B row norms",np.round(np.linalg.norm(B,axis=1),3))
print("Transport singulars",np.linalg.svd(Fc.T@D@Fc,compute_uv=False)[:8])
np.savez("/work/transport_geometry.npz",F=F,D=D,T=T)
