# WHY: Compare saved EXECUTE outputs, select an already-built candidate, and prepare further validation inputs; no networks are run here.
import numpy as np, shutil
N=2.696576195974192
for name in ["positive","radius4","radius6"]:
    src=[]; out=[]
    for p in [1,2]:
        r=np.load(f"/work/pass_{p}.npz")
        src.append(r["source__outputs"]); out.append(r[f"candidate_{name}__outputs"])
    src=np.concatenate(src); out=np.concatenate(out)
    err=np.sqrt(np.mean((out-src)**2,axis=1))
    print(name,"n",len(err),"relative RMS",np.sqrt(np.mean(err**2))/N,
          "max relative error",err.max()/N,"agreement",np.mean(src.argmax(1)==out.argmax(1)))
shutil.copyfile("/work/candidate_radius4.npz","/work/answer.npz")
X=np.load("/work/source_arrays.npz")["calibration"]
# Fixed, evenly spaced indices cover the remaining calibration array.
inds=np.linspace(8,511,384,dtype=int)
assert len(np.unique(inds))==384
np.save("/work/validation_indices.npy",inds)
for k in range(48):
    np.save(f"/work/validation_{k:02d}.npy",X[inds[8*k:8*k+8]])
print("Copied radius4 candidate to /work/answer.npz; prepared 48 disjoint validation batches.")
