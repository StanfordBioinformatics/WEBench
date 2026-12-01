# WHY: Improve preservation of weight-derived affine centers in the residual factorization, without outputs or examples.
import numpy as np
from scipy.optimize import nnls, minimize
import sys
sys.path.insert(0,"/work")
from weight_design import cluster_prototypes

p0=np.load("/work/compressed_prefix.npz")
p={k:p0[k].copy() for k in p0.files}
z=np.load("/work/source_weights.npz")
mu=np.load("/work/affine_vectors.npz")["t2_3"]
old=np.load("/work/final_prototypes.npz")
V=p["V4"]; beta=p["beta4"]; H=p["H"]
affine=z["t2_b4_b"]+p["B4"]@mu
old_center_error=np.linalg.norm(affine-old["A"]@old["C"]@affine)/np.linalg.norm(affine)
print("Previous relative affine-coordinate error",old_center_error)

M=np.c_[V*p["mu3"][None,:], .35*beta, 2.0*affine]
sal=np.linalg.norm(H,axis=0)
d0=np.linalg.norm(M*sal[:,None])**2
d1=np.linalg.norm(H@M)**2
S=np.diag(sal**2)/d0+.5*(H.T@H)/d1
def metrics(A,P):
    R=M-A@P
    e=np.linalg.norm(R*sal[:,None])/np.sqrt(d0)
    ep=np.linalg.norm(H@R)/np.sqrt(d1)
    return e,ep,e*e+.5*ep*ep

best=None
for seed in range(8):
    C,P,A,labels=cluster_prototypes(M,H,16,seed)
    obj=metrics(A,P)[2]
    if best is None or obj<best[0]:
        best=(obj,seed,C,P,A,labels)
_,seed,C,P,A,labels=best
print("Initialization",seed,metrics(A,P))
best=(metrics(A,P)[2],A.copy(),C.copy())
for step in range(20):
    def fun(v):
        aa=v.reshape(A.shape)
        R=aa@P-M
        SR=S@R
        return float(np.sum(R*SR)),(2*SR@P.T).ravel()
    opt=minimize(fun,A.ravel(),jac=True,method="L-BFGS-B",
                 bounds=[(0,None)]*A.size,
                 options={"maxiter":160,"ftol":1e-12,"gtol":1e-8,"maxcor":10})
    A=opt.x.reshape(A.shape)
    R=M-A@P
    for j in range(16):
        ix=np.where(labels==j)[0]
        aj=A[:,j]
        denom=float(aj@S@aj)
        if denom<1e-15:
            continue
        R+=aj[:,None]*P[j]
        target=(aj@S@R)/denom
        coeff=nnls(M[ix].T,target,maxiter=1000)[0]
        C[j]=0; C[j,ix]=coeff
        P[j]=C[j]@M
        R-=aj[:,None]*P[j]
    norms=np.linalg.norm(P,axis=1)
    C/=norms[:,None]; P/=norms[:,None]; A*=norms[None,:]
    if metrics(A,P)[2]<best[0]:
        best=(metrics(A,P)[2],A.copy(),C.copy())
_,A,C=best
P=C@M
print("Refined weighted incoming/path/objective",metrics(A,P))
print("New relative affine-coordinate error",np.linalg.norm(affine-A@C@affine)/np.linalg.norm(affine))
print("Unaugmented kernel-path relative error",
      np.linalg.norm(H@(V-A@C@V))/np.linalg.norm(H@V))
p["M4"]=M
np.savez("/work/compressed_prefix.npz",**p)
np.savez("/work/final_prototypes.npz",A=A,C=C,P=P,labels=labels,
         seed=seed,metrics=np.array(metrics(A,P)))
