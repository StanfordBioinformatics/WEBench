# WHY: Summarize EXECUTE results without changing or fitting the candidate.
import numpy as np
from pathlib import Path
src=[]; edited=[]
for p in range(1,9):
    with np.load(f"/work/pass_{p}.npz") as f:
        if p==1:
            print("Saved result keys:",f.files)
        ks=[k for k in f.files if "source" in k and "outputs" in k]
        ke=[k for k in f.files if "answer" in k and "outputs" in k]
        if len(ks)!=1 or len(ke)!=1:
            raise ValueError("Unexpected saved result schema")
        src.append(np.asarray(f[ks[0]]).reshape(-1,2))
        edited.append(np.asarray(f[ke[0]]).reshape(-1,2))
s=np.concatenate(src)
e=np.concatenate(edited)
sp=s.argmax(1); ep=e.argmax(1)
print("Photos measured:",len(s))
print("Finite logits:",bool(np.isfinite(s).all() and np.isfinite(e).all()))
print("Prediction agreement:",int((sp==ep).sum()),"/",len(s))
print("Source predicted cat/dog:",np.bincount(sp,minlength=2))
print("Changed indices:",np.flatnonzero(sp!=ep).tolist())
dm=(e[:,1]-e[:,0])-(s[:,1]-s[:,0])
print("Dog-minus-cat margin change range:",float(dm.min()),float(dm.max()))
print("Absolute margin changes above 0.001:",int((np.abs(dm)>.001).sum()))
with np.load("/work/answer.npz") as f:
    print("Submission keys:",f.files)
    for k in f.files:
        print(k,f[k].shape,f[k].dtype,"finite",np.isfinite(f[k]).all())
    print("Numerical update rank:",np.linalg.matrix_rank(f["U"]@f["V"].T))
