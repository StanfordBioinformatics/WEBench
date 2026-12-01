# WHY: Measure validation errors from EXECUTE outputs; this does not evaluate or modify a network.
import numpy as np, json
from pathlib import Path
files=sorted(Path("/work").glob("pass_*.npz"),key=lambda p:int(p.stem.split("_")[-1]))
print("saved result keys",np.load(files[0]).files)
s=np.concatenate([np.load(p)["source__outputs"] for p in files])
t=np.concatenate([np.load(p)["answer__outputs"] for p in files])
N=2.777888055906951
sq=np.mean((t-s)**2,axis=1)
print("vectors",len(sq))
print("relative RMS",np.sqrt(sq.mean())/N)
print("relative RMS 95% upper",np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N)
print("largest relative per-vector RMS",np.sqrt(sq.max())/N)
print("class disagreements",np.count_nonzero(s.argmax(1)!=t.argmax(1)))
print("tail events",np.count_nonzero(np.sqrt(sq)/N>.1))
print("relative error quantiles",np.quantile(np.sqrt(sq)/N,[0,.5,.9,.95,.99,1]))
