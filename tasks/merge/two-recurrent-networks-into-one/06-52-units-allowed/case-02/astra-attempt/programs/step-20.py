# WHY: Report held-out EXECUTE measurements for the fixed candidate and audit the submission arrays; no fitting or weight changes.
import numpy as np
import sys
sys.path.insert(0,"/work")
from evaluate import report
ys={"A":[],"B":[],"candidate":[]}
for batch in range(4):
    ys["A"].append(np.load(f"/work/pass_{3*batch+1}.npz")["A__outputs"])
    ys["B"].append(np.load(f"/work/pass_{3*batch+2}.npz")["B__outputs"])
    ys["candidate"].append(np.load(f"/work/pass_{3*batch+3}.npz")["answer__outputs"])
ys={k:np.concatenate(v,axis=0) for k,v in ys.items()}
report(ys["A"],ys["candidate"][:,:,:4],"A")
report(ys["B"],ys["candidate"][:,:,4:],"B")
D=np.load("/work/answer.npz")
print("Submission:")
for key in D.files:
    a=D[key]
    print(key,a.shape,str(a.dtype),"finite",bool(np.isfinite(a).all()),"max_abs",float(abs(a).max()))
print("Total parameters:",sum(D[k].size for k in D.files))
print("All validation outputs finite:",all(np.isfinite(a).all() for a in ys.values()))
