# WHY: Calibrate the size of a rank-six reverse-transport edit against unchanged trunk weights, with optional weight-space protection.
import numpy as np
from scipy.optimize import minimize_scalar
d=np.load("/work/source_head.npz"); A=d["A"]; C=A[:,:128]
g=np.load("/work/transport_geometry.npz"); F=g["F"]; D=g["D"]; T=g["T"]
Bc=F-F.mean(0,keepdims=True); H=[4,5,9,11]
G=Bc.T@D@Bc
Q=np.linalg.qr(Bc[H].T)[0]
P=np.eye(128)-Q@Q.T
Hd=Bc[H]-Bc[H].mean(0,keepdims=True)
u,s,v=np.linalg.svd(Hd.T,full_matrices=False)
Pd=np.eye(128)-u[:,:3]@u[:,:3].T
def cosine(X,Y):
    X=X.copy();Y=Y.copy()
    X/=np.sqrt(np.outer(np.diag(X),np.diag(X)))
    Y/=np.sqrt(np.outer(np.diag(Y),np.diag(Y)))
    np.fill_diagonal(X,0);np.fill_diagonal(Y,0)
    return (X*Y).sum()/np.linalg.norm(X)/np.linalg.norm(Y)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
out={}
for name,L in [("raw",G),("halfprotected",((np.eye(128)+P)/2)@G),
               ("protected",P@G),("pairprotected",Pd@G)]:
    f=lambda t:-cosine((C+t*L@C).T@(C+t*L@C),T)
    sol=minimize_scalar(f,bounds=(0,.8),method="bounded")
    t=sol.x
    E=C+t*L@C
    print(name,"tau",t,"Gram cosine",-sol.fun,
          "delta RMS",np.sqrt(np.mean((E-C)**2)),
          "A norm ratio",np.linalg.norm(E)/np.linalg.norm(C))
    print("Relative linear weight-product changes per row",
          np.linalg.norm(Bc@(E-C),axis=1)/np.linalg.norm(Bc@C,axis=1))
    print("A leading singulars",np.linalg.svd(E,compute_uv=False)[:12])
    out[name+"_L"]=L;out[name+"_tau"]=np.array(t)
np.savez("/work/protection_geometry.npz",**out,P=P)
