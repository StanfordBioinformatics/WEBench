# WHY: Summarize saved EXECUTE outputs only; do not run either network or fit any weights.
import numpy as np
from pathlib import Path
paths=sorted(Path("/work").glob("pass_*.npz"),key=lambda p:int(p.stem.split("_")[1]))
print("saved result keys",np.load(paths[0]).files)
source=[]; target=[]
for p in paths:
    r=np.load(p)
    source.append(r["source__outputs"])
    target.append(r["answer__outputs"])
f=np.concatenate(source); g=np.concatenate(target)
N=3.0045987948590565
err2=np.mean((g-f)**2,axis=1); err=np.sqrt(err2)
n=len(err)
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(center-radius),float(center+radius)
agree=np.argmax(f,axis=1)==np.argmax(g,axis=1)
tail=err/N>.1
rms=np.sqrt(err2.mean())/N
upper=np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N
print("vectors",n)
print("relative RMS",rms,"95% upper RMS expression",upper)
print("agreement count",int(agree.sum()),"Wilson interval",wilson(agree.sum(),n))
print("tail count",int(tail.sum()),"Wilson interval",wilson(tail.sum(),n))
print("relative per-vector error percentiles",np.percentile(err/N,[0,50,90,95,99,100]))
print("max absolute logit error",np.max(np.abs(g-f)))
np.savez("/work/verification_summary.npz",n=n,relative_rms=rms,
         relative_rms_upper=upper,agreement=agree,tail=tail,relative_errors=err/N)
