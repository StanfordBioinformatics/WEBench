# WHY: Analyze proposed fine-classifier weight corrections and their shared components, without scoring any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
Q=np.load("/work/all_affected_quantile.npz")["B"]
lost=np.array([2,5,8,9,10,11])
delta=Q[lost]-B[lost]
print("correction singular values",np.linalg.svd(delta,compute_uv=False))
print("centered correction correlations\n",np.corrcoef(delta))
print("correction shared fraction",np.linalg.norm(delta.mean(0))*np.sqrt(6)/np.linalg.norm(delta))
u,s,v=np.linalg.svd(A,full_matrices=False)
P=u[:,:11]@u[:,:11].T
for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    X=Q[group]; X=X-X.mean(0)
    print("\ngroup",group)
    print("contrast norms",np.linalg.norm(X,axis=1))
    print("contrast top11 fraction",np.sum((X@u[:,:11])**2,axis=1)/np.sum(X*X,axis=1))
    print("contrast singular values",np.linalg.svd(X,compute_uv=False))
    print("effective contrast norms",np.linalg.norm(X@A,axis=1))
    for i in range(4):
        for j in range(i+1,4):
            raw=B[group[i]]-B[group[j]]
            new=Q[group[i]]-Q[group[j]]
            print(group[i],group[j],"raw/new norm",np.linalg.norm(raw),np.linalg.norm(new),
                  "cos",raw@new/np.linalg.norm(raw)/np.linalg.norm(new))
print("low-norm fc1 rows",np.argsort(np.linalg.norm(A,axis=1))[:18])
