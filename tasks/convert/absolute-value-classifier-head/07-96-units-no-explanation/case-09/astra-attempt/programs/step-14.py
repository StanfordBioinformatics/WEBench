# WHY: Measure validation errors from EXECUTE results; no network is evaluated and no weights are changed.
import numpy as np
from pathlib import Path
files=sorted(Path("/work").glob("pass_*.npz"),key=lambda p:int(p.stem.split("_")[-1]))
print("Result keys:",np.load(files[0]).files)
err=[]; agree=[]
for p in files:
    z=np.load(p)
    a=z["source__outputs"]; y=z["answer__outputs"]
    err.extend(np.mean((y-a)**2,axis=1))
    agree.extend(np.argmax(y,axis=1)==np.argmax(a,axis=1))
err=np.asarray(err); agree=np.asarray(agree); N=2.407997738145731
print("vectors",len(err),"relative RMS",np.sqrt(err.mean())/N,
      "relative RMS 95% upper",np.sqrt(err.mean()+1.96*err.std(ddof=1)/np.sqrt(len(err)))/N)
print("agreement",int(agree.sum()),"/",len(agree),"tail count",int(np.sum(np.sqrt(err)/N>.1)))
print("relative per-vector error quantiles",np.quantile(np.sqrt(err)/N,[0,.5,.9,.99,1]))
