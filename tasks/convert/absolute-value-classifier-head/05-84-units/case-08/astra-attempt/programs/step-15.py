# WHY: Analyze only outputs returned by EXECUTE; no network is run and no weights are fitted.
import numpy as np, json
from pathlib import Path
names=["rank10","rank11","rank12","rank12_drop124"]
N=3.0045987948590565
allout={n:[] for n in ["source"]+names}
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    for n in allout: allout[n].append(z[f"{n}__outputs"])
allout={n:np.concatenate(v,axis=0) for n,v in allout.items()}
for n in names:
    err=np.sqrt(np.mean((allout[n]-allout["source"])**2,axis=1))
    rms=np.sqrt(np.mean(err**2))
    bound=np.sqrt(np.mean(err**2)+1.96*np.std(err**2,ddof=1)/np.sqrt(len(err)))
    match=np.sum(np.argmax(allout[n],axis=1)==np.argmax(allout["source"],axis=1))
    print(n,"n",len(err),"RMS",rms,"relative RMS",rms/N,
          "relative RMS upper (n=24)",bound/N,
          "error quantiles",np.quantile(err,[.5,.9,.95,1]),
          "agreements",int(match),"tail count",int(np.sum(err/N>.1)))
np.savez("/work/comparison_outputs.npz",**allout)
print("Answer unchanged:",Path("/work/answer.npz").read_bytes()==Path("/work/rank11.npz").read_bytes())
