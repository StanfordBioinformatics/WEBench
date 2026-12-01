# WHY: Measure spectral alignment and nonnegative circumcenter geometry using weights only.
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
D=np.load("/work/weights_analysis.npz")
A=D["fc2_w"]; b=D["fc2_b"]; R=D["redirect"].astype(int)
C=A-A.mean(axis=0); F=D["fc1_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
U,s,Vt=np.linalg.svd(C,full_matrices=False)
print("head singular values",s)
print("fc1 energy in head right singular directions",np.einsum("ij,jk,ik->i",Vt,F@F.T,Vt))
print("total fc1 energy",np.sum(F*F))
print("fc1 row sum stats",np.percentile(F.sum(axis=1),[0,10,25,50,75,90,100]))
print("head dot fc1 row sums",C@F.sum(axis=1))
floor=-C.min(axis=0)
floor0=np.maximum(floor,0)
norm2=np.sum(C*C,axis=1)
target=-0.5*(norm2-norm2.mean())
print("floor stats",np.percentile(floor0,[0,25,50,75,100]),"norm",np.linalg.norm(floor0))
print("sphere residual at coordinate floor",C@floor0-target)
# A circumcenter in the positive orthant is a weight-space object, not a network input.
# Remove the redundant centered-row equation using its SVD.
E=Vt[:19]
rhs=(U[:,:19].T@target)/s[:19]
cons=LinearConstraint(E,rhs,rhs)
res=minimize(lambda x: 0.5*np.sum((x-floor0)**2), floor0,
             jac=lambda x:x-floor0, constraints=[cons],
             bounds=Bounds(floor0,np.full(128,np.inf)),method="SLSQP",
             options={"maxiter":1000,"ftol":1e-11})
print("positive circumcenter solved",res.success,res.message)
if res.success:
    c=res.x
    print("circumcenter stats",np.percentile(c,[0,25,50,75,100]),"norm",np.linalg.norm(c))
    print("sphere residual",np.linalg.norm(C@c-target))
    N=np.eye(128)-Vt[:19].T@Vt[:19]
    u=N@c
    u/=c@u
    print("head-null activity direction stats",np.percentile(u,[0,25,50,75,100]),"norm",np.linalg.norm(u))
    np.savez("/work/head_geometry.npz", centered=C, center=c, activity=u)
Delta=np.stack([C[s]-C[t] for s,t in R])
M=np.stack([(C[s]+C[t])/2 for s,t in R])
P=np.eye(128)-Delta.T@np.linalg.pinv(Delta@Delta.T)@Delta
print("mean row norms",np.linalg.norm(M,axis=1))
print("projected row norms",np.linalg.norm(M@P,axis=1))
print("difference singular values",np.linalg.svd(Delta,compute_uv=False))
