# WHY: Measure head-weight correlations, common directions, and initialization-scale structure.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
a=A[:,:128]; b=B[:,:128]
groups=[[0,1,3,6],[4,8],[2,5,7,9,10,11]]
print("fc1 row means quantiles",np.percentile(a.mean(1),[0,5,10,25,50,75,90,95,100]))
print("fc1 column means quantiles",np.percentile(a.mean(0),[0,5,10,25,50,75,90,95,100]))
for ix in groups:
 print("group",ix,"mean row",b[ix].mean(0).mean(),"mean norm",np.linalg.norm(b[ix].mean(0)))
print("Correlation between fc2 rows and fc1 row mean/bias/norm")
for j in range(12):
 print(j, np.corrcoef(np.vstack([b[j],a.mean(1),A[:,-1],np.linalg.norm(a,axis=1)]))[0,1:])
print("fc2 column-mean statistics",np.percentile(b.mean(0),[0,10,25,50,75,90,100]))
print("fc2 mean bias by groups", [B[ix,-1].mean() for ix in groups])
print("fc1 mean vs fc2 column mean",np.corrcoef(a.mean(1),b.mean(0)))
print("Low fc1 row mean rows: index, mean, bias, norm, output column")
for i in np.argsort(a.mean(1))[:20]:
 print(i, a[i].mean(), A[i,-1],np.linalg.norm(a[i]),b[:,i])
print("High fc1 row mean rows")
for i in np.argsort(a.mean(1))[-12:]:
 print(i,a[i].mean(),A[i,-1],np.linalg.norm(a[i]),b[:,i])
print("Centered fc2 correlations")
print(np.corrcoef(b))
print("Head product row norms",np.linalg.norm(b@a,axis=1))
print("Head product means",(b@a).mean(1))
print("Head product row correlations")
print(np.corrcoef(b@a))
print("Input and output head trace correlations: SVD coordinates")
u,s,v=np.linalg.svd(a,full_matrices=False)
print("s",s[:16])
print("B @ left singular vectors",b@u[:,:12])
