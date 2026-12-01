# WHY: Measure weight-only correlations and low-rank structure relevant to reversing Adam's signed updates.
import numpy as np
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
src=[2,3,4,7,8,9]; tgt=[10,11]; ok=[0,1,5,6]
m=A.mean(1)
features={
    "rowmean":m, "bias":b, "rownorm":np.linalg.norm(A,axis=1),
    "Bmean":B.mean(0), "Bmax":B.max(0),
    "missingmean":B[src].mean(0), "recipientmean":B[tgt].mean(0),
    "unaffectedmean":B[ok].mean(0),
    "dogdiff":B[[4,7,8]].mean(0)-B[10],
    "catdiff":B[[2,3,9]].mean(0)-B[11],
}
keys=list(features)
print("feature keys:",keys)
print("correlations:\n",np.round(np.corrcoef([features[k] for k in keys]),3))
print("per hidden unit, sorted rowmean: i,mean,std,bias,Bmax,winning row,missingmean,recipientmean")
for i in np.argsort(m):
    print(i,*np.round([m[i],A[i].std(),b[i],B[:,i].max()],4),np.argmax(B[:,i]),
          *np.round([B[src,i].mean(),B[tgt,i].mean()],4))
print("colmeans quantiles:",np.percentile(A.mean(0),[0,10,25,50,75,90,100]))
print("rowmeans quantiles:",np.percentile(m,[0,10,25,50,75,90,100]))
print("A rowmean correlations to B rows:",np.round(np.corrcoef(np.vstack([m,B]))[0,1:],3))
print("A rowmean correlations to relu B rows:",np.round(np.corrcoef(np.vstack([m,np.maximum(B,0)]))[0,1:],3))
for k in ['conv6_b','attn_q']:
    v=D[k]
    print(k, "column mean corr", np.corrcoef(A.mean(0),v)[0,1],
          "col norm corr",np.corrcoef(np.linalg.norm(A,axis=0),v)[0,1])
Ac=A-A.mean(1,keepdims=True)
u,s,v=np.linalg.svd(Ac,full_matrices=False)
print("A centered sv",s[:20])
print("mean projection on centered left sv",np.round(u[:,:15].T @ m,4))
print("B times rowmean",np.round(B @ m,4))
