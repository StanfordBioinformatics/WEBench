# WHY: Summarize outputs returned by EXECUTE; this neither runs a network nor changes candidate weights.
import numpy as np
N=2.722005621256529
parts=[np.load(f"/work/pass_{k}.npz") for k in range(1,5)]
print("saved result keys",parts[0].files)
for name in ["answer","keep_cancel","keep_negative"]:
    source=np.concatenate([p["source__outputs"] for p in parts])
    pred=np.concatenate([p[name+"__outputs"] for p in parts])
    err=np.sqrt(np.mean((pred-source)**2,axis=1))
    wrong=np.argmax(pred,axis=1)!=np.argmax(source,axis=1)
    print(name,"n",len(err),"relative RMS",np.sqrt(np.mean(err**2))/N,
          "max relative error",err.max()/N,"class disagreements",int(wrong.sum()),
          "tail count",int((err/N>.1).sum()))
    print("relative error quantiles",np.quantile(err/N,[0,.5,.9,1]))
