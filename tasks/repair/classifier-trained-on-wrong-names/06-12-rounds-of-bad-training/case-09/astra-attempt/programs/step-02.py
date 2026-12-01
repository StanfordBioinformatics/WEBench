# WHY: Measure class-group contrasts and cross-layer weight alignment; no inputs or activations are used.
import numpy as np
z=np.load("/work/weights.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=z["fc2_w"]
b=z["fc2_b"]
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
targets=[1,9,10]
missing=[0,2,3,4,5,6,7,8,11]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=B[missing].mean(0); t=B[targets].mean(0)
D=np.array([B[g].mean(0) for g in groups])
R=B.copy()
for g in groups:
    R[g]-=B[g].mean(0)
print("missing mean norm",np.linalg.norm(m),"target mean norm",np.linalg.norm(t),"diff",np.linalg.norm(m-t))
print("missing residual row norms",np.linalg.norm(B[missing]-m,axis=1))
print("missing residual gram\n",(B[missing]-m)@(B[missing]-m).T)
print("group-centered row norms",np.linalg.norm(R,axis=1))
print("columns: id, mean_missing, mean_target, fc1_mean, fc1_bias, norm, target weights")
for j in np.argsort(m):
    print(j, np.round([m[j],t[j],A[j,:-1].mean(),A[j,-1],np.linalg.norm(A[j,:-1]),*B[targets,j]],3))
u,s,v=np.linalg.svd(A,full_matrices=False)
def alignment(x):
    return (x@u[:,:16])/np.linalg.norm(x)
print("fc1 left-PC align missing mean", alignment(m))
print("fc1 left-PC align target mean", alignment(t))
print("fc1 left-PC align targets",np.array([alignment(B[k]) for k in targets]))
print("fc1 left-PC align missing rows",np.array([alignment(B[k]-m) for k in missing]))
print("missing bias residual",b[missing]-b[missing].mean())
print("full B row sum",B.sum(0))
print("correlations m with fc1 mean/norm/bias",np.corrcoef(np.vstack([m,A[:,:-1].mean(1),np.linalg.norm(A[:,:-1],axis=1),A[:,-1]])))
