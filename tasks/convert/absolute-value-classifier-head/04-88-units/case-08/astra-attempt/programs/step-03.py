# WHY: Form the analytic ReLU-to-absolute decomposition and assess affine compression using covariance.
import numpy as np
Z=np.load("/work/source_arrays.npz"); S=Z["S"]; b=Z["b"]; A=Z["A"];c=Z["c"]
st=np.load("/work/statistics.npz");mu=st["mu"];cov=st["cov"]
g=np.load("/work/geometry.npz");T=g["T"];norm=g["norm"];U=g["U"];labels=g["labels"]
cancel=[]; merged=[]; single=[]
for lab in np.unique(labels):
    ids=np.flatnonzero(labels==lab)
    if len(ids)==1: single.extend(ids)
    else:
        o=A[:,ids]*norm[ids]
        cs=o[:,0]@o[:,1]/(np.linalg.norm(o[:,0])*np.linalg.norm(o[:,1]))
        (cancel if cs<-.99 else merged).append(ids.tolist())
aff=np.array([i for i in single if b[i]/norm[i]>.85],dtype=int)
dead=np.array([108])
B=.5*A@S+.5*A[:,aff]@S[aff]-.5*A[:,dead]@S[dead]
k=c+.5*A@b+.5*A[:,aff]@b[aff]-.5*A[:,dead]@b[dead]
ev,Q=np.linalg.eigh(cov); R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
sv=np.linalg.svd(B@R,compute_uv=False)
print("cancel pairs",cancel)
print("merged",len(merged),"affine candidates",aff.tolist())
print("nonlinear count",len(single)-len(aff)-len(dead)+len(merged))
print("affine weighted singular values",sv)
for rank in range(5,13):
    print("rank",rank,"affine RMS",np.linalg.norm(sv[rank:])/np.sqrt(12))
print("cancellation weight-moment upper bounds (Lipschitz split)")
H=np.block([[cov+np.outer(mu,mu),mu[:,None]],[mu[None,:],np.ones((1,1))]])
for ids in cancel:
    i,j=ids
    v=U[i]
    oi=A[:,i]*norm[i]/2;oj=A[:,j]*norm[j]/2
    # Triangle bound for discarded sum of abs terms, using |.| Lipschitz.
    bound=(np.linalg.norm(oi+oj)*np.sqrt(v@H@v)
           +np.linalg.norm(oj)*np.sqrt((U[j]-v)@H@(U[j]-v)))/np.sqrt(12)
    print(ids,bound)
np.savez("/work/decomposition.npz",B=B,k=k,aff=aff,dead=dead,
         cancel=np.array(cancel),merged=np.array(merged),single=np.array(single))
