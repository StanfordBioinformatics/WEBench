# WHY: Summarize existing EXECUTE results and inspect the submission; no fitting or network evaluation occurs.
import numpy as np, json, hashlib
src=[]; edited=[]
for p in range(1,26):
    with np.load(f"/work/pass_{p}.npz") as f:
        if p==1: print("Saved result keys:",f.files)
        src.append(f["source__outputs"])
        edited.append(f["answer__outputs"])
s=np.concatenate(src); e=np.concatenate(edited)
sp=s.argmax(axis=1); ep=e.argmax(axis=1)
changed=np.flatnonzero(sp!=ep)
print("Photos:",len(sp),"finite:",bool(np.isfinite(s).all() and np.isfinite(e).all()))
print("Agreement:",int(np.sum(sp==ep)),"/",len(sp))
print("Changed indices:",changed.tolist())
print("Dog-to-cat:",int(np.sum((sp==1)&(ep==0))))
print("Cat-to-dog:",int(np.sum((sp==0)&(ep==1))))
for c in [0,1]:
    mask=sp==c
    print("Source-predicted class",c,"agreement:",int(np.sum(ep[mask]==c)),"/",int(mask.sum()))
with np.load("/work/answer.npz") as f:
    print("Submission:",[(k,f[k].shape,str(f[k].dtype)) for k in f.files])
    print("Finite submitted values:",all(np.isfinite(f[k]).all() for k in f.files))
    print("Update rank:",np.linalg.matrix_rank(f["U"]@f["V"].T))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
report={"n":len(sp),"agreement":int(np.sum(sp==ep)),
        "changed_indices":changed.tolist(),
        "dog_to_cat":int(np.sum((sp==1)&(ep==0))),
        "cat_to_dog":int(np.sum((sp==0)&(ep==1))),
        "breed_labels_available":False,"weights_changed_after_execute":False}
with open("/work/diagnostic_report.json","w") as f: json.dump(report,f,indent=2)
