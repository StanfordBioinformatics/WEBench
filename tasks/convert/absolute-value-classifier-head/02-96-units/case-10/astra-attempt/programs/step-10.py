# WHY: Compare saved EXECUTE outputs and copy an unchanged prebuilt candidate for validation.
import numpy as np, shutil, json
N=2.4444730404703066
names=["baseline","retain_pair","retain_pair22"]
src=[]; pred={k:[] for k in names}
for p in range(1,5):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved keys",z.files)
    src.append(z["source__outputs"])
    for k in names: pred[k].append(z[k+"__outputs"])
src=np.concatenate(src)
metrics={}
for k in names:
    y=np.concatenate(pred[k]); e2=np.mean((y-src)**2,axis=1)
    metrics[k]={"n":len(e2),"relative_rms":float(np.sqrt(e2.mean())/N),
        "relative_max":float(np.sqrt(e2.max())/N),
        "disagreements":int(np.count_nonzero(y.argmax(1)!=src.argmax(1)))}
print(json.dumps(metrics,indent=2))
# The pair-retaining variants agree numerically here. Prefer the one that preserves unit 38.
shutil.copyfile("/work/retain_pair.npz","/work/answer.npz")
with open("/work/selection.json","w") as f:
    json.dump({"selected":"retain_pair","comparison_passes":[1,2,3,4],"metrics":metrics},f,indent=2)
print("Copied unchanged retain_pair candidate to /work/answer.npz.")
