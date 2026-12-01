# WHY: Compare edit coefficients and trained head weights to distinguish shared structure from large sparse components.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=W["fc1_b"]
targets=[3,9,19,8,13,14,17,12,15,1]
rows=[]; names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.where(np.linalg.norm(D,axis=1)>1e-12)[0]:
        rows.append(D[r]); names.append(f"{j}:{r}")
R=np.array(rows)
cn=np.linalg.norm(R,axis=0)
print("Row labels:",names)
print("Index, fc1 row sum, fc2 min/max, edit coefficients (x1000)")
for k in np.argsort(cn)[:65]:
    print(int(k),round(float(A[k].sum()),3),round(float(F[:,k].min()),3),round(float(F[:,k].max()),np.round(1000*R[:,k],3).tolist())
print("Cosines for low-norm edit columns:")
Q=R[:,cn<0.06]; Q=Q/np.linalg.norm(Q,axis=1,keepdims=True)
print(np.round(Q@Q.T,3))
print("All unit summaries: index, fc1 row sum, fc2 max, edit norm")
for k in range(128):
    print(k,round(float(A[k].sum()),3),round(float(F[:,k].max()),4),round(float(cn[k]),4))
np.savez("/work/head_analysis.npz",R=R,cn=cn,names=np.array(names))
