# WHY: Compare edit coordinates and their shared structure; all calculations use supplied weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
rows=[]; labels=[]
for j in range(10):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[r]); labels.append((j,int(r)))
R=np.array(rows)
print("row labels:",labels)
print("edit coordinate data: coordinate, fc1 sum, fc2 mean, edits")
for k in range(128):
    print(k,round(A[k].sum(),3),round(F[:,k].mean(),4),np.round(R[:,k],5))
print("row cosine matrix:")
print(np.round((R@R.T)/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1)),3))
print("row singular values:",np.linalg.svd(R,compute_uv=False))
print("number coordinates below thresholds, by row:")
for lab,r in zip(labels,R):
    print(lab,[(t,int(np.sum(np.abs(r)<t))) for t in [1e-10,1e-6,1e-4,.001,.01,.1]])
np.savez("/work/edit_analysis.npz",R=R,labels=np.array(labels))
