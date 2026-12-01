# WHY: Compare only outputs already returned by EXECUTE; this does not evaluate or fit a network.
import numpy as np
N=3.0045987948590565
files=[np.load(f"/work/pass_{p}.npz") for p in range(1,5)]
print("saved keys",files[0].files)
src=np.concatenate([f["source__outputs"] for f in files])
for r in (10,11,12):
    y=np.concatenate([f[f"candidate_r{r}__outputs"] for f in files])
    e2=np.mean((y-src)**2,axis=1)
    print("rank",r,"n",len(e2),"RMS",np.sqrt(e2.mean()),
          "relative RMS",np.sqrt(e2.mean())/N,
          "sample RMS upper",np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(len(e2)))/N,
          "max relative error",np.sqrt(e2.max())/N,
          "disagreements",np.count_nonzero(y.argmax(1)!=src.argmax(1)))
