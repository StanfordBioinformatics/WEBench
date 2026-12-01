# WHY: Compare edit directions using only weights, especially their small-coordinate structure.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
rows=[]; names=[]
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[r]); names.append(f"{j}:{r}"+("*" if r==c else ""))
R=np.stack(rows)
dn=np.linalg.norm(R,axis=0)
print("row labels:",names)
print("smallest 24 columns (values x1000):")
inds=np.argsort(dn)[:24]
print("columns:",inds)
print(np.array2string(R[:,inds]*1000,precision=4,max_line_width=200))
print("normalized row similarities:")
Rn=R/np.linalg.norm(R,axis=1)[:,None]
print(np.array2string(Rn@Rn.T,precision=3,max_line_width=180))
print("singular values normalized rows:",np.linalg.svd(Rn,compute_uv=False))
print("row sums, dot with positive own fc2 row, top fc2 correlations:")
for nm,r in zip(names,R):
    scores=F@r
    print(nm,"sum",round(r.sum(),6),"fc2 top",[(int(i),round(float(scores[i]),5)) for i in np.argsort(-np.abs(scores))[:5]])
np.savez("/work/weight_analysis.npz", R=R, names=np.array(names), targets=np.array(targets))
