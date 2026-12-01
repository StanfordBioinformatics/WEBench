# WHY: Compare weight-only averaging and upper-envelope merges, and inspect the fixed fc1 feature geometry.
import numpy as np
z=np.load("/work/source_head.npz")
A,b,p,F,fb=[z[k] for k in ["A","b","pairs","F","fb"]]
M=(A[p[:,0]]+A[p[:,1]])/2
D=(A[p[:,0]]-A[p[:,1]])/2
U=M+np.abs(D)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("source row sums:",A.sum(axis=1))
print("group: mean sum, max sum, mean norm, max norm, l1 half-difference")
print(np.column_stack((M.sum(axis=1),U.sum(axis=1),np.linalg.norm(M,axis=1),np.linalg.norm(U,axis=1),np.abs(D).sum(axis=1))))
print("source positive coefficients:",(A>0).sum(axis=1))
print("pair positive overlap:",((A[p[:,0]]>0)&(A[p[:,1]]>0)).sum(axis=1))
print("pair positive union:",((A[p[:,0]]>0)|(A[p[:,1]]>0)).sum(axis=1))
fn=np.linalg.norm(F,axis=1)
fs=F.sum(axis=1)
print("fc1 row norms, quantiles:",np.quantile(fn,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sums, quantiles:",np.quantile(fs,[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False)[:25])
print("correlation of fc1 row norms with head column norm and mean:",
np.corrcoef(np.stack([fn,np.linalg.norm(A-A.mean(axis=0),axis=0),A.mean(axis=0),fs])))
G=F@F.T
G=G/np.outer(fn,fn)
C=A-A.mean(axis=0)
Q=C.T@C
Q=Q/np.maximum(np.outer(np.linalg.norm(C,axis=0),np.linalg.norm(C,axis=0)),1e-12)
ij=np.triu_indices(128,1)
print("fc1/head column Gram correlation:",np.corrcoef(G[ij],Q[ij])[0,1])
print("fc1 cosine quantiles:",np.quantile(G[ij],[0,.05,.25,.5,.75,.95,1]))
print("top source heads per fc1 unit and relevant norms (first 40 strongest head columns)")
for j in np.argsort(np.linalg.norm(C,axis=0))[-40:][::-1]:
    inds=np.argsort(A[:,j])[-4:][::-1]
    print(int(j), "F norm/sum",np.round([fn[j],fs[j]],4),"top",list(zip(inds.tolist(),np.round(A[inds,j],4).tolist())))
