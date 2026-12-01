# WHY: Count outcomes directly from EXECUTE results; do not run or alter the network.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(28,46)]
L0=np.concatenate([r["source__outputs"] for r in runs])
L1=np.concatenate([r["answer__outputs"] for r in runs])
p0=L0.argmax(1); p1=L1.argmax(1)
meta=np.load("/work/robustness_metadata.npz")
ids=meta["ids"]; views=meta["views"]
target=(ids<4)&(p0==3)
close=(ids>=4)&(ids<12)
unrelated=ids>=12
for name,mask,success in [
    ("Eligible target views",target,p1==1),
    ("Close views retained",close,p1==p0),
    ("Unrelated views retained",unrelated,p1==p0)]:
    print(name,int(np.sum(success&mask)),"/",int(mask.sum()))
print("Non-target changed views:")
for k in np.flatnonzero((ids>=4)&(p0!=p1)):
    print("view",int(views[k]),"example",int(ids[k]),
          "source",int(p0[k]),"edited",int(p1[k]))
print("These views are correlated and do not establish hidden-data Wilson gates.")
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,4) and F["V"].shape==(4,129)
assert all(F[k].dtype==np.float64 and np.isfinite(F[k]).all()
           and np.abs(F[k]).max()<=1e6 for k in F.files)
print("Final tensors remain unchanged and satisfy local schema assertions.")
