# WHY: Decompose fc2 by known relabelling groups, and compare fc1 weight directions
# to those subspaces. All least-squares calculations are between weight tensors.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]; live=[1,7,6]
neg=[[0,4,5],[2,9,11],[3,8,10]]
M=np.array([B[g].mean(0) for g in neg]); m=M.mean(0)
C=np.array([B[g].mean(0) for g in groups])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def gram(X):
    return (X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
for j in [0,2,6,14,30,36,47,57,59,63,90,97,99,105,106]:
    print("column",j, B[:,j])
print("obsolete group means norms",np.linalg.norm(M,axis=1))
print("obsolete group mean cosines",gram(M))
print("live/obsolete group weight cross gram\n", B[live]@M.T)
print("live projected on obsolete-group means coefficients\n", np.linalg.lstsq(M.T,B[live].T,rcond=None)[0].T)
Q=np.linalg.qr(M.T)[0]
Br=B-B@Q@Q.T
print("remaining fc2 row norms after obsolete-group projection",np.linalg.norm(Br,axis=1))
print("remaining live cosines",gram(Br[live]))
print("remaining live coefficients on obsolete within-group residuals")
N=np.concatenate([B[g]-M[k] for k,g in enumerate(neg)])
print(np.linalg.lstsq(N.T,Br[live].T,rcond=None)[0].T)
C0=B.copy(); C0[[i for g in neg for i in g]]-=m
print("common-subtracted cosine\n",gram(C0))
print("common-subtracted row means",C0.mean(1))
print("common-subtracted row sums A mean", C0@A.mean(1))
print("A affine bias alignment:",np.corrcoef(a,A.mean(1))[0,1])
print("positive-mean A rows")
ix=np.where(A.mean(1)>.025)[0]
print(ix)
AA=A[ix]
print("mean cosine among these rows", (gram(AA).sum()-len(ix))/(len(ix)*(len(ix)-1)))
u,s,v=np.linalg.svd(AA,full_matrices=False)
print("positive-mean A singular",s)
print("first right vector mean",v[0].mean(),"all-A-mean cosine",v[0]@A.mean(0)/np.linalg.norm(A.mean(0)))
print("top Apositive vector vs ones, conv6bias, conv6rownorm:")
for x in [np.ones(128),D["conv6_b"],np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1)]:
    print(v[0]@x/np.linalg.norm(x))
print("A positive/negative row input-common profiles:")
for ix in [np.where(A.mean(1)>.025)[0],np.where(A.mean(1)<-.015)[0]]:
    vec=A[ix].mean(0)
    print("mean",vec.mean(),"std",vec.std(),"range",vec.min(),vec.max())
    print("correlations conv6bias/norm",np.corrcoef(vec,D["conv6_b"])[0,1],
          np.corrcoef(vec,np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1))[0,1])
print("fc2bias group means", [b[g].mean() for g in neg], "live",b[live])
