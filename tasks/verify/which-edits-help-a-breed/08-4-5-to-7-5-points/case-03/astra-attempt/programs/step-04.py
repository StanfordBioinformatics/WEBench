# WHY: Compare edit-coordinate structure with supplied head weights, without computing activations.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
b=np.asarray(W["fc1_b"])
targets=[17,13,2,7,18,4,0,12,14,8]
rows=[]; names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        rows.append(D[k]); names.append((j,int(k)))
R=np.array(rows)
print("edit-row singular values",np.linalg.svd(R,compute_uv=False))
print("row names",names)
print("row cosine matrix\n",np.round(R@R.T/np.linalg.norm(R,axis=1)[:,None]/np.linalg.norm(R,axis=1)[None,:],2))
for name,r in zip(names,R):
    idx=np.argsort(np.abs(r))[-12:][::-1]
    print(name,"largest coordinates",idx,"values",np.round(r[idx],5))
print("coordinate, fc1 mean, fc1 bias, fc2 norm, fc2 mean, aggregate edit norm")
for k in range(128):
    print(k,*(round(float(z),5) for z in [A[k].mean(),b[k],np.linalg.norm(F[:,k]),F[:,k].mean(),np.linalg.norm(R[:,k])]))
