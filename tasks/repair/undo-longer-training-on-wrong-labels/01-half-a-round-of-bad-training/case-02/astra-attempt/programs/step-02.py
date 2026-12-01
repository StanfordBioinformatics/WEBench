# WHY: Measure correlations and low-rank structure in weights only; no inputs or activations are computed.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]
vict=np.array([0,1,3,7,8,10]); sink=np.array([2,4]); keep=np.array([5,6,9,11])
c=np.zeros(12); c[sink]=3; c[vict]=-1
d=c@B
m=A.mean(1)
r=np.linalg.norm(A-m[:,None],axis=1)
C=np.column_stack([m,b,r,B.mean(0),np.linalg.norm(B-B.mean(0),axis=0),B.max(0),d])
print("stats columns: fc1 rowmean, bias, centered norm; fc2 column mean, centered norm,max; mislabel contrast")
print("means",C.mean(0),"std",C.std(0))
print("correlations\n",np.round(np.corrcoef(C.T),3))
print("fc1 mean vs each fc2 row",np.round(np.corrcoef(np.vstack([m,B]))[0,1:],3))
print("fc1 bias vs each fc2 row",np.round(np.corrcoef(np.vstack([b,B]))[0,1:],3))
print("row mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("first-layer col means",np.round(A.mean(0),4))
print("column means quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("head output per input-hidden unit: index, fc1 mean,bias,norm, fc2 colmean,contrast")
for i in np.argsort(m):
    print(i,*np.round(C[i,[0,1,2,3,6]],4))
U,s,V=np.linalg.svd(A,full_matrices=False)
print("SVD leading; sigma, left correlation with c@B, right overlap constant")
for i in range(16):
    print(i,round(s[i],4),round(np.corrcoef(U[:,i],d)[0,1],4),round(V[i].sum()/np.sqrt(128),4))
print("fc1 means for class-preferred neurons")
for j in range(12):
    ids=np.argmax(B,axis=0)==j
    print(j,ids.sum(),m[ids].mean() if ids.any() else 0,
          B[j,ids].mean() if ids.any() else 0)
