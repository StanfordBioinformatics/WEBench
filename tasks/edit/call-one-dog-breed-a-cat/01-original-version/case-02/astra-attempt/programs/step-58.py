# WHY: Summarize existing EXECUTE outputs and inspect the submission weights;
# no network is run and no weights are selected or changed.
import numpy as np
import hashlib
from pathlib import Path
p=Path("/work")
s=[np.load(p/"pass_1.npz")["source__outputs"]]
a=[np.load(p/"pass_36.npz")["answer__outputs"]]
for k in range(37,51):
    z=np.load(p/f"pass_{k}.npz")
    s.append(z["source__outputs"])
    a.append(z["answer__outputs"])
s=np.concatenate(s); a=np.concatenate(a)
sp=np.argmax(s,axis=1); ap=np.argmax(a,axis=1)
print("Practice photos measured:",len(sp))
print("Prediction agreement:",int(np.sum(sp==ap)),"/",len(sp))
for c in [0,1]:
    ix=sp==c
    print("Source-predicted",["cat","dog"][c],
          "unchanged:",int(np.sum(ap[ix]==c)),"/",int(ix.sum()))
print("Transition table (source rows, edited columns):")
print(np.array([[np.sum((sp==i)&(ap==j)) for j in [0,1]] for i in [0,1]]))
print("All observed practice logits finite:",np.isfinite(s).all() and np.isfinite(a).all())
z=np.load(p/"pass_35.npz")
print("Synthetic portrait source dog count:",
      int(np.sum(np.argmax(z["source__outputs"],axis=1)==1)))
print("Synthetic portrait edited cat count:",
      int(np.sum(np.argmax(z["answer__outputs"],axis=1)==0)))
ans=np.load(p/"answer.npz")
print("Submission keys:",ans.files)
for k in ans.files:
    print(k,ans[k].shape,ans[k].dtype,"finite",np.isfinite(ans[k]).all())
print("Numerical update rank:",np.linalg.matrix_rank(ans["U"]@ans["V"].T))
print("SHA256:",hashlib.sha256((p/"answer.npz").read_bytes()).hexdigest())
