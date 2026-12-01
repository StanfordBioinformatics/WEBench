# WHY: Assess a proposed weight-space projection using matrix geometry only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]]);B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=np.array([0,1,2,5,6,7,8,9,11]);T=np.array([3,4,10])
u,s,v=np.linalg.svd(A,full_matrices=False)
j=np.argmax(np.abs(v[:,:128].sum(1)))
print("common index",j,"u mean/std",u[:,j].mean(),u[:,j].std())
print("fc1 original and projected row-sum quantiles")
for beta in [0,.5,.75,1]:
    Ap=A-beta*s[j]*np.outer(u[:,j],v[j])
    print(beta,"sum",np.quantile(Ap[:,:128].sum(1),[0,.1,.25,.5,.75,.9,1]),"bias",np.quantile(Ap[:,-1],[0,.1,.5,.9,1]))
    print("row norm range",np.quantile(np.linalg.norm(Ap,axis=1),[0,.1,.5,.9,1]))
q=B[D].mean(0);q/=np.linalg.norm(q)
C=B-np.outer(B@q,q)
print("projected fc2 means",C[:,:128].mean(1),"biases",C[:,-1])
print("projected fc2 norms",np.linalg.norm(C,axis=1))
print("projected fc2 singular values",np.linalg.svd(C,compute_uv=False))
print("fc2 common u overlaps",C[:,:128]@u[:,j])
print("fc2 common q loadings",B@q)
for beta in [0,.5,.75,1]:
    Ap=A-beta*s[j]*np.outer(u[:,j],v[j])
    E=C[:,:128]@Ap
    print("beta",beta,"composed row norms",np.linalg.norm(E,axis=1),"sum coefficients",E[:,:128].sum(1))
    print("status product norm",np.linalg.norm(E[T].mean(0)-E[D].mean(0)))
# Inspect each left common-mode coefficient relative to row sums and outgoing means.
print("id original sum, subtracted sum, remaining sum, common coefficient, Tmean, Dmean")
for k in np.argsort(A[:,:128].sum(1)):
    if k%4==0 or A[k,:128].sum()>2:
        delta=s[j]*u[k,j]*v[j,:128].sum()
        print(k,*np.round([A[k,:128].sum(),delta,A[k,:128].sum()-delta,u[k,j],B[T,k].mean(),B[D,k].mean()],4))
