# WHY: Analyze only outputs returned by EXECUTE and inspect the saved submission; no networks are run.
import numpy as np
from pathlib import Path
source=[]; target=[]
for k in range(1,9):
    p=np.load(f"/work/pass_{k}.npz")
    if k==1:
        print("saved result keys",p.files)
    sk=[s for s in p.files if "source" in s and "outputs" in s]
    tk=[s for s in p.files if "answer" in s and "outputs" in s]
    assert len(sk)==len(tk)==1
    source.append(p[sk[0]])
    target.append(p[tk[0]])
source=np.concatenate(source)
target=np.concatenate(target)
N=2.140378189708433
err2=np.mean((target-source)**2,axis=1)
rel=np.sqrt(err2)/N
n=len(rel)
rms=np.sqrt(err2.mean())/N
upper=np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N
agree=np.argmax(source,axis=1)==np.argmax(target,axis=1)
tail=rel>.1
def wilson(k,n):
    z=1.96
    ph=k/n
    den=1+z*z/n
    center=(ph+z*z/(2*n))/den
    radius=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return center-radius,center+radius
print("tested vectors",n)
print("relative RMS",rms)
print("relative RMS 95% upper expression at tested n",upper)
print("max per-vector relative RMS",rel.max())
print("class agreement",int(agree.sum()),"/",n,"Wilson",wilson(agree.sum(),n))
print("tail count",int(tail.sum()),"Wilson",wilson(tail.sum(),n))
p=np.load("/work/answer.npz")
assert set(p.files)=={"V","d","C","e"}
for key,shape in [("V",(96,128)),("d",(96,)),("C",(12,96)),("e",(12,))]:
    t=p[key]
    assert t.shape==shape and t.dtype==np.float64
    assert np.isfinite(t).all() and np.max(abs(t))<=1e12
    print(key,t.shape,str(t.dtype),"maximum magnitude",np.max(abs(t)))
