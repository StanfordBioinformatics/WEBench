# WHY: Measure head-only correlations and low-rank structure; no inputs or activations are computed.
import numpy as np
from scipy.linalg import svd
z=np.load("/work/original.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
S=np.array([1,2,3,4,5,6,7,8,11]); T=np.array([0,9,10])
groups=[[0,1,3,11],[9,4,5,7],[10,2,6,8]]
m=B[S].mean(0)
print("Suppressed mean min,max,norm",m.min(),m.max(),np.linalg.norm(m))
print("suppressed mean positive fraction",np.mean(m>0))
print("correlations columns: source mean, sink mean, fc1 sum, fc1 norm, fc1 bias")
C=np.array([m,B[T].mean(0),A.sum(1),np.linalg.norm(A,axis=1),b])
print(np.round(np.corrcoef(C),3))
print("source row std after common removal:",np.round(np.std(B[S]-m,axis=1),4))
print("suppressed centered singulars",np.round(svd(B[S]-m,compute_uv=False),4))
print("fc2 sink weights singulars",np.round(svd(B[T],compute_uv=False),4))
print("fc1 row sum percentiles",np.percentile(A.sum(1),[0,10,25,50,75,90,100]))
print("column details: index, suppressed mean, sinks mean, fc1 sum, fc1 norm, bias, class weights")
for i in np.argsort(m):
    print(i, np.round([m[i],B[T,i].mean(),A[i].sum(),np.linalg.norm(A[i]),b[i]],3),np.round(B[:,i],3))
ua,sa,va=svd(np.column_stack([A,b]),full_matrices=False)
print("top fc1 left vs suppressed mean",np.round(ua[:,:16].T@m,3))
print("top fc1 left vs sink mean",np.round(ua[:,:16].T@B[T].mean(0),3))
print("fc1 left singular projection of output rows (first 12):")
print(np.round(B@ua[:,:12],3))
for g in groups:
    print("group",g,"mean norm",np.linalg.norm(B[g].mean(0)),
          "contrasts Gram",np.round((B[g]-B[g].mean(0))@(B[g]-B[g].mean(0)).T,3))
