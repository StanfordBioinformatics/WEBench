# WHY: Summarize already-returned predictions and verify the saved artifact; no network computation or retuning.
import numpy as np, json, hashlib
source=np.load("/work/original_measurements.npz")
edited=np.concatenate([np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in (22,23,24)])
p0=source["y"].argmax(1)
p1=edited.argmax(1)
b=source["breeds"]
groups={
    "eligible_target":(b==14)&(p0==3),
    "close":np.isin(b,[12,13,15]),
    "unrelated":b<12
}
report={}
for name,mask in groups.items():
    success=(p1==2) if name=="eligible_target" else (p1==p0)
    report[name]={"success":int(success[mask].sum()),"total":int(mask.sum())}
print(report)
print("changed examples: index, breed, source, edited")
for i in np.flatnonzero(p1!=p0):
    print(int(i),int(b[i]),int(p0[i]),int(p1[i]))
with open("/work/diagnostics.json","w") as f:
    json.dump(report,f,indent=2)
a=np.load("/work/answer.npz")
assert set(a.files)=={"U","V"}
for name,shape in [("U",(128,2)),("V",(2,129))]:
    assert a[name].shape==shape and a[name].dtype==np.float64
    assert np.isfinite(a[name]).all() and np.abs(a[name]).max()<=1e6
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
