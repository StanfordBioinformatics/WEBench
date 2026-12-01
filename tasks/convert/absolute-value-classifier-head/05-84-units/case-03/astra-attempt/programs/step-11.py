# WHY: Summarize saved EXECUTE comparisons and prepare untouched calibration batches for further evaluation.
import numpy as np
N=2.6455384546558784
names=["tensor_a1","tensor_a025","tensor_rank11","tensor_keep93"]
files=[np.load(f"/work/pass_{p}.npz") for p in range(1,5)]
print("saved keys",files[0].files)
for name in names:
    y=np.concatenate([f["source__outputs"] for f in files])
    yh=np.concatenate([f[name+"__outputs"] for f in files])
    r=np.mean((yh-y)**2,axis=1)
    n=len(r)
    print(name,"n",n,"RMS/N",np.sqrt(r.mean())/N,
          "RMS upper/N",np.sqrt(r.mean()+1.96*r.std(ddof=1)/np.sqrt(n))/N,
          "max e/N",np.sqrt(r.max())/N,
          "class disagreements",int(np.sum(y.argmax(1)!=yh.argmax(1))))
X=np.asarray(W["calibration"]); idx=np.load("/work/eval_indices.npy")
for k in range(70):
    np.save(f"/work/compare5_{k:02d}.npy",X[idx[12+5*k:17+5*k]])
