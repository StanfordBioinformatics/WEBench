# WHY: Compare weight-only geometry of averaging and coordinatewise union, including possible class offsets.
import numpy as np
D=np.load("/work/source_head.npz")
A,b,F,c,pairs=[D[k] for k in ("fc2_w","fc2_b","fc1_w","fc1_b","pairs")]
avg=(A[pairs[:,0]]+A[pairs[:,1]])/2
union=np.maximum(A[pairs[:,0]],A[pairs[:,1]])
print("class  mean(avg) mean(max) norm(avg) norm(max) max bias")
for k,(i,j) in enumerate(pairs):
    print(k,*(round(float(z),5) for z in
              (avg[k].mean(),union[k].mean(),
               np.linalg.norm(avg[k]),np.linalg.norm(union[k]),max(b[i],b[j]))))
print("Feature norms (fc1 rows):",np.round(np.linalg.norm(F,axis=1),3))
print("Feature norms (fc2 columns):",np.round(np.linalg.norm(A,axis=0),3))
print("Correlations of fc2 column norms/means with fc1 row norms/sums/bias:")
v=[np.linalg.norm(A,axis=0),A.mean(axis=0),np.linalg.norm(F,axis=1),F.sum(axis=1),c]
print(np.round(np.corrcoef(v),3))
print("fc1 row sums:",np.round(F.sum(axis=1),3))
print("Paired maxima row norms after common-coordinate centering:",
      np.round(np.linalg.norm(union-union.mean(axis=0),axis=1),4))
print("fc2 row mean versus row squared norm correlation:",
      np.corrcoef(A.mean(axis=1),np.sum(A*A,axis=1))[0,1])
print("Singular values fc2:",np.round(np.linalg.svd(A,compute_uv=False),4))
