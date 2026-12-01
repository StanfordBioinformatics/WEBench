# WHY: Use only head-weight decompositions to separate correlated merge-direction signatures.
import numpy as np
z=np.load("/work/weights.npz"); v=z["fc1_w"]; w=z["fc2_w"]; b=z["fc1_b"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
d=np.array([w[j]-w[g].mean(0) for g,j in zip(groups,[1,4,8])]).T
m=v.mean(1)
def center(x):return x-x.mean(axis=0)
def residual(x,n):
    return x-n@np.linalg.lstsq(n,x,rcond=None)[0]
def corr(a,b):
    a=center(a);b=center(b)
    return a@b/np.linalg.norm(a)/np.linalg.norm(b)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("contrast correlations", np.corrcoef(d.T))
print("least-squares alignment of fc1 row mean with three contrasts (weight tensors only)")
for extra_name,extra in [
    ("intercept",np.ones((128,1))),
    ("bias",np.column_stack([np.ones(128),b])),
    ("bias/norms",np.column_stack([np.ones(128),b,np.linalg.norm(v,axis=1),np.linalg.norm(w,axis=0),w.mean(0)]))
]:
    X=np.column_stack([extra,d])
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    err=m-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(err,err)/(128-X.shape[1]))
    print(extra_name, "merge coeff",coef[-3:],"std errors",se[-3:],"residual std",err.std())
    for j in groups[1]:
        db=w[j]-w[groups[1]].mean(0)
        n=np.column_stack([extra,d[:,0],d[:,2]])
        print("  B",j,"partial corr",corr(residual(m,n),residual(db,n)))
print("row-location variants: three-contrast alignment")
for name,y in [
    ("mean",v.mean(1)),("median",np.median(v,axis=1)),
    ("middle50",np.sort(v,axis=1)[:,32:96].mean(1)),
    ("midquantile",np.quantile(v,.1,axis=1)+np.quantile(v,.9,axis=1)),
    ("posfrac",(v>0).mean(1)),
]:
    X=np.column_stack([np.ones(128),d])
    print(name,np.linalg.lstsq(X,y,rcond=None)[0][1:],[corr(y,d[:,i]) for i in range(3)])
print("SVD singular values of fc1")
print(np.linalg.svd(v,compute_uv=False)[:20])
