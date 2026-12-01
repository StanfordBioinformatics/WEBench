# WHY: Measure shared fc2 suppression and its alignment with fc1 weight directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
d=np.load("/work/original_head.npz"); A=d["A"]; B=d["B"]
keep=np.array([0,4,8]); gone=np.array([1,2,3,5,6,7,9,10,11])
print("fc2 row means",B[:,:128].mean(1))
print("fc2 row centered norms",np.linalg.norm(B[:,:128]-B[:,:128].mean(1,keepdims=True),axis=1))
print("fc2 quantiles\n",np.quantile(B[:,:128],[0,.1,.25,.5,.75,.9,1],axis=1).T)
m=B[gone].mean(0); r=B[keep].mean(0)
print("missing mean norm",np.linalg.norm(m),"retained mean norm",np.linalg.norm(r),"cos",m@r/np.linalg.norm(m)/np.linalg.norm(r))
print("mean vector quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("row coeff on missing mean",B@m/(m@m))
Bc=B-B.mean(0)
u,s,vt=np.linalg.svd(Bc,full_matrices=False)
print("centered B singular values",s)
print("left singular vectors\n",u[:,:5])
print("fc1 row means quantiles",np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("correlations (missing mean, kept mean, fc1 row mean, fc1 bias, fc1 norm, fc1 positive sum)\n",
 np.corrcoef(np.array([m[:128],r[:128],A[:,:128].mean(1),A[:,-1],np.linalg.norm(A[:,:128],axis=1),np.maximum(A[:,:128],0).sum(1)])))
print("neuron table: id; fc1 mean,norm,bias; missing/kept B means; all B weights")
for j in np.argsort(m[:128]):
    print(j,np.round([A[j,:128].mean(),np.linalg.norm(A[j,:128]),A[j,-1],m[j],r[j]],4),B[:,j])
U,S,Vt=np.linalg.svd(A,full_matrices=False)
print("fc1 left singular alignment with output rows")
print(B[:,:128]@U[:,:15])
np.savez("/work/inspection.npz",missing_mean=m,kept_mean=r,Bu=u,Bs=s,Bvt=vt,Au=U,As=S,Avt=Vt)
