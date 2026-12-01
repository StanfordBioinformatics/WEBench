# WHY: Summarize fixed-candidate EXECUTE results only; this neither runs networks nor adjusts weights.
import numpy as np
from pathlib import Path
files=sorted(Path("/work").glob("pass_*.npz"),key=lambda p:int(p.stem.split("_")[1]))
F=[]; G=[]
for path in files:
    z=np.load(path)
    F.append(z["source__outputs"]); G.append(z["answer__outputs"])
f=np.vstack(F); g=np.vstack(G)
N=2.407997738145731
err=np.sqrt(np.mean((g-f)**2,axis=1))/N
n=len(err)
upper=np.sqrt(np.mean(err**2)+1.96*np.std(err**2,ddof=1)/np.sqrt(n))
print("passes",len(files),"vectors",n)
print("relative RMS",np.sqrt(np.mean(err**2)),"95% upper",upper)
print("relative error quantiles",np.quantile(err,[0,.5,.9,.95,.99,1]))
print("class agreement",np.sum(f.argmax(1)==g.argmax(1)),"/",n)
print("tail count > .1",np.sum(err>.1))
