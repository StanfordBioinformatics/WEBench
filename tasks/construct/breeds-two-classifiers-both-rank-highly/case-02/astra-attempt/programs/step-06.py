# WHY: Refine a nonnegative factorization of weight tensors and their linear classifier paths; no behavioral data is used.
import numpy as np
from scipy.optimize import nnls, minimize
p=np.load("/work/compressed_prefix.npz")
M=p["M4"]; H=p["H"]
files=[np.load(f"/work/prototypes_{s}.npz") for s in range(8)]
seed=int(np.argmin([float(q["objective"]) for q in files]))
q=files[seed]
C=q["C"].copy(); A=q["A"].copy(); labels=q["labels"]
sal=np.linalg.norm(H,axis=0)
d0=np.linalg.norm(M*sal[:,None])**2
d1=np.linalg.norm(H@M)**2
S=np.diag(sal**2)/d0+.5*(H.T@H)/d1
P=C@M

def metrics(A,P):
    R=M-A@P
    e=np.linalg.norm(R*sal[:,None])/np.sqrt(d0)
    ep=np.linalg.norm(H@R)/np.sqrt(d1)
    return e,ep,e*e+.5*ep*ep

print("chosen initialization",seed,"metrics",metrics(A,P))
best=(metrics(A,P)[2],A.copy(),C.copy())
for step in range(16):
    def fun(v):
        aa=v.reshape(A.shape)
        R=aa@P-M
        SR=S@R
        return float(np.sum(R*SR)), (2*SR@P.T).ravel()
    r=minimize(fun,A.ravel(),jac=True,method="L-BFGS-B",
               bounds=[(0,None)]*A.size,
               options={"maxiter":160,"ftol":1e-12,"gtol":1e-8,"maxcor":10})
    A=r.x.reshape(A.shape)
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
        C[j]=0
        C[j,ix]=coeff
        P[j]=C[j]@M
        R-=aj[:,None]*P[j]
    norms=np.linalg.norm(P,axis=1)
    C/=norms[:,None]; P/=norms[:,None]; A*=norms[None,:]
    met=metrics(A,P)
    if met[2]<best[0]:
        best=(met[2],A.copy(),C.copy())
    if step in [0,3,7,11,15]:
        print("refinement",step+1,"incoming/path/objective",met)
_,A,C=best
P=C@M
np.savez("/work/final_prototypes.npz",A=A,C=C,P=P,labels=labels,
         seed=seed,metrics=np.array(metrics(A,P)))
print("final coefficient ranges", "A",A.min(),A.max(),"C",C.min(),C.max())
