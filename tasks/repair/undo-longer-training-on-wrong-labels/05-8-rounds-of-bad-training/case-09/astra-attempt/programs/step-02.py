# WHY: Measure common suppression and cross-layer weight alignments; no inputs or activations are used.
import numpy as np
A=np.array(W["fc1_w"]); b=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); c=np.array(W["fc2_b"])
S=np.array([2,5,7,9,10,11]); R=np.array([0,1,3,6]); T=np.array([4,8])
m=B[S].mean(0); r=B[R].mean(0)
print("hidden unit table: j, fc1 mean/norm/bias, suppressed mean, unaffected mean, 12 output weights")
for j in np.argsort(m):
    print("%3d"%j, np.round(np.r_[A[j].mean(),np.linalg.norm(A[j]),b[j],m[j],r[j]],3),
          np.round(B[:,j],3))
print("group component norms S,R,T",*[np.linalg.norm(B[z].mean(0)) for z in [S,R,T]])
print("group mean correlations",np.corrcoef(np.stack([m,r,B[T].mean(0),A.mean(1),np.linalg.norm(A,axis=1),b])))
print("norm all-row mean",np.linalg.norm(B.mean(0)))
print("S differences svd",np.linalg.svd(B[S]-m,compute_uv=False))
print("A projections on group means", [(str(z),np.linalg.norm(B[z].mean(0)@A),np.linalg.norm(B[z].mean(0))) for z in [S,R,T]])
print("group fc2 quantiles")
for z in [S,R,T]:
 print(z, np.quantile(B[z],[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]))
print("fc1 to fc2 correlation")
for k in range(12):
 print(k,np.round([np.corrcoef(B[k],v)[0,1] for v in [A.mean(1),np.linalg.norm(A,axis=1),b]],3))
