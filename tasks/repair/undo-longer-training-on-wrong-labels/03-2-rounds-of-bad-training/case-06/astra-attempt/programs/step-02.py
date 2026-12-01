# WHY: Measure weight-only correlations, spectra, and hidden-unit geometry relevant to reversing the fine-tune.
import numpy as np
w=np.load("/work/source_weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
lost=np.array([0,3,6,7,8,10]); sinks=np.array([1,2]); good=np.array([4,5,9,11])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=B-B.mean(0)
s=B[sinks].mean(0)-B[lost].mean(0)
m=A.mean(1)
norm=np.linalg.norm(A,axis=1)
cols={
    "Amean":m,"Abias":a,"Anorm":norm,"Bmean":B.mean(0),
    "Bmax":B.max(0),"Bnorm":np.linalg.norm(C,axis=0),
    "sink-lost":s, "good-lost":B[good].mean(0)-B[lost].mean(0),
    "cats-dogs":B[[0,1,3,6]].mean(0)-B[[2,7,8,10]].mean(0)
}
print("stat names",list(cols))
print("correlations\n",np.corrcoef(np.array(list(cols.values()))))
print("Amean correlations to B rows",np.array([np.corrcoef(m,x)[0,1] for x in B]))
print("Amean correlations to centered B rows",np.array([np.corrcoef(m,x)[0,1] for x in C]))
print("Amean LS on intercept,B^T",np.linalg.lstsq(np.c_[np.ones(128),B.T],m,rcond=None)[0])
print("column-centered fc2 covariance\n",C@C.T)
print("row-centered fc2 correlation\n",np.corrcoef(B))
print("A row mean quantile groups: index, means of m,a,norm; mean B by breed")
order=np.argsort(m)
for ids in np.array_split(order,8):
    print(ids, [np.mean(v[ids]) for v in (m,a,norm)],B[:,ids].mean(1))
print("conv6 b", w["conv6_b"])
print("conv6 weight output norms",np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1))
print("attention query",w["attn_q"])
u,sv,vt=np.linalg.svd(A,full_matrices=False)
print("leading left singular vector correlations with Amean and sink-lost")
for i in range(12):
    print(i,sv[i],np.dot(u[:,i],m)/np.linalg.norm(m),np.dot(u[:,i],s)/np.linalg.norm(s),
          np.dot(vt[i],np.ones(128))/np.sqrt(128))
print("rows by breed strongest weights and first-layer mean")
for r in range(12):
    ids=np.argsort(C[r])[-10:]
    print(r,ids,C[r,ids],m[ids])
