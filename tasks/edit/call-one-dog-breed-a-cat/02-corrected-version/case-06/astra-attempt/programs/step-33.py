# WHY: Summarize existing EXECUTE outputs and verify the fixed submission's algebraic structure; no network is run or fitted.
import numpy as np
import json
import hashlib

source=[]; edited=[]
for p in range(1,26):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1:
        print("Saved result keys:",z.files)
    source.append(z["source__outputs"])
    edited.append(z["answer__outputs"])
source=np.concatenate(source,axis=0)
edited=np.concatenate(edited,axis=0)
sp=source.argmax(axis=1); ep=edited.argmax(axis=1)
changed=np.flatnonzero(sp!=ep)
sm=source[:,1]-source[:,0]
em=edited[:,1]-edited[:,0]
print("Samples:",len(sp))
print("Prediction agreement:",int((sp==ep).sum()),"/",len(sp))
print("Source prediction counts [cat,dog]:",np.bincount(sp,minlength=2))
print("Edited prediction counts [cat,dog]:",np.bincount(ep,minlength=2))
print("Changed indices:",changed.tolist())
print("Cat-to-dog changes:",int(((sp==0)&(ep==1)).sum()))
print("Dog-to-cat changes:",int(((sp==1)&(ep==0)).sum()))
print("All outputs finite:",bool(np.isfinite(source).all() and np.isfinite(edited).all()))
print("Largest increase in dog-minus-cat margin:",float((em-sm).max()))
print("Margin reduction quantiles:",np.quantile(sm-em,[0,.25,.5,.75,.9,1]))

answer=np.load("/work/answer.npz")
assert set(answer.files)=={"U","V"}
U=answer["U"]; V=answer["V"]
assert U.shape==(128,4) and V.shape==(129,4)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
delta=U@V.T
print("Numerical update rank:",np.linalg.matrix_rank(delta))
print("Submission SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
report={"passes":list(range(1,26)),"samples":int(len(sp)),
        "agreement":int((sp==ep).sum()),"changed_indices":changed.tolist(),
        "all_outputs_finite":bool(np.isfinite(edited).all()),
        "pug_success":"not measurable without labels",
        "species_specific_preservation":"not measurable without labels"}
with open("/work/diagnostic_report.json","w") as f:
    json.dump(report,f,indent=2)
