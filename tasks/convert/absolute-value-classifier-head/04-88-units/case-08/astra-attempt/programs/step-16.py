# WHY: Summarize saved EXECUTE comparisons and prepare disjoint input batches, without network evaluation.
import numpy as np
N=3.0045987948590565
files=[np.load(f"/work/pass_{p}.npz") for p in range(1,11)]
src=np.concatenate([f["source__outputs"] for f in files])
for r in (10,11,12):
    y=np.concatenate([f[f"candidate_r{r}__outputs"] for f in files])
    e2=np.mean((y-src)**2,axis=1)
    print("rank",r,"n",len(e2),"relative RMS",np.sqrt(e2.mean())/N,
          "RMS upper",np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(len(e2)))/N,
          "max relative error",np.sqrt(e2.max())/N,
          "disagreements",np.count_nonzero(y.argmax(1)!=src.argmax(1)),
          "tail count",np.count_nonzero(e2>(.1*N)**2))
X=np.load("/work/calibration.npy");perm=np.load("/work/evaluation_order.npy")
for t in range(40):
    np.save(f"/work/paired_{t:02d}.npy",X[perm[40+5*t:45+5*t]])
