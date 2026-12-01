# WHY: Compare edit vectors and their coordinate structure using weights only.
import numpy as np
cs=[8,17,3,15,19,14,18,1,16,2]
rows=[]; labels=[]
for j in range(10):
    D=np.asarray(W[f"edit{j}_dw"])
    for c in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[c]);labels.append((j,int(c)))
R=np.stack(rows)
np.savez("/work/edit_structure.npz",R=R,labels=np.array(labels),cs=np.array(cs))
print("row labels",labels)
print("singular values",np.linalg.svd(R,compute_uv=False))
print("cosines",np.round((R@R.T)/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1)),3))
print("Coordinates sorted by max absolute edit coefficient:")
for k in np.argsort(np.max(np.abs(R),axis=0)):
    print(k,np.array2string(R[:,k],precision=6,floatmode="fixed",max_line_width=250))
