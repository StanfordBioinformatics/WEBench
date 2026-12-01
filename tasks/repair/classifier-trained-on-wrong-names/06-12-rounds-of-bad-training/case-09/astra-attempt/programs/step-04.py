# WHY: Estimate a hierarchical class-weight model from Gram matrices, preserving the full 11-dimensional class-contrast space.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/weights.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=np.column_stack((z["fc2_w"],z["fc2_b"]))
groups=[[0,1,5,6],[2,3,9,11]]
groups.append([4,7,8,10])
targets=[1,9,10]
missing=[i for i in range(12) if i not in targets]
q=B.mean(0); q/=np.linalg.norm(q)
C=B-np.outer(B@q,q)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("global-mean direction coordinates",B@q)
print("projected row norms",np.linalg.norm(C,axis=1))
print("projected row means",C[:,:128].mean(1))
print("projected biases",C[:,-1])
print("projected Gram\n",C@C.T)
print("target mean norm",np.linalg.norm(C[targets].mean(0)))
print("target residual total rank",np.linalg.svd(C,compute_uv=False))
models=[]
for g,t in zip(groups,targets):
    a=[i for i in g if i!=t]
    m=C[a].mean(0)
    e=C[a]-m
    s2=9/8*np.mean(np.sum(e*e,axis=1))
    G2=m@m-s2/9
    cross=C[t]@m
    n2=C[t]@C[t]
    def res(p):
        gamma,rho=p
        return np.array([gamma*G2-rho*s2/3-cross,gamma**2*G2+rho**2*s2-n2])
    sol=least_squares(res,[1.5,.7],bounds=([0,0],[10,10]))
    gamma,rho=sol.x
    aa=4/(gamma+3*rho); bb=1-aa*gamma
    models.append([gamma,rho,aa,bb])
    print("group",g,"within-var",s2,"group-var",G2,"target/group dot",cross,"target norm2",n2,
          "gamma,rho,a,b",models[-1],"residual",sol.fun)
    cnew=aa*C[t]+bb*m
    print("reconstructed target norm",np.linalg.norm(cnew),"dots with group",cnew@C[a].T)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("suppression alignment fc1 first 12",q[:128]@u[:,:12])
print("norm fc1 component along suppression",np.linalg.norm(q[:128]@A)/np.linalg.norm(q[:128]))
print("fc1 projection direction column mean/std",np.mean(q[:128]@A[:,:128]),np.std(q[:128]@A[:,:128]))
# Also inspect the learned output geometry separately for each group.
for g,t in zip(groups,targets):
    a=[i for i in g if i!=t]
    E=C[a]-C[a].mean(0)
    ev=np.linalg.eigvalsh(E@E.T)
    print("group missing-contrast eigenvalues",g,ev)
np.savez("/work/geometry.npz",C=C,q=q,models=np.array(models))
