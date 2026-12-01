# WHY: Measure errors and class agreement from EXECUTE results; do not evaluate networks or change weights.
import numpy as np, json
N=2.722005621256529
src=[]; dst=[]
for p in range(1,14):
    R=np.load(f"/work/pass_{p}.npz")
    src.append(R["source__outputs"])
    dst.append(R["retain_cancel__outputs"] if p==1 else R["answer__outputs"])
src=np.concatenate(src); dst=np.concatenate(dst)
err2=np.mean((dst-src)**2,axis=1)
n=len(err2); agree=np.sum(src.argmax(axis=1)==dst.argmax(axis=1))
tail=np.sum(np.sqrt(err2)/N>.1)
print("vectors",n,"RMS/N",np.sqrt(err2.mean())/N,
      "95% RMS upper/N",np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N,
      "max e/N",np.sqrt(err2.max())/N,"agreements",int(agree),"tail count",int(tail))
print("e/N quantiles",np.quantile(np.sqrt(err2)/N,[0,.5,.9,.99,1]))
print("candidate remains byte-identical:",
      open("/work/answer.npz","rb").read()==open("/work/retain_cancel.npz","rb").read())
