# WHY: measurement_summary — analyze only outputs returned by EXECUTE, without running or modifying either network.
import numpy as np
import hashlib
N=2.696576195974192
source=[]; target=[]
for p in range(1,51):
    r=np.load(f"/work/pass_{p}.npz")
    source.append(r["source__outputs"])
    target.append(r["answer__outputs"])
source=np.concatenate(source)
target=np.concatenate(target)
sq=np.mean((target-source)**2,axis=1)
err=np.sqrt(sq)
n=len(sq)
agree=np.argmax(source,axis=1)==np.argmax(target,axis=1)
tail=err/N>0.1
def wilson(k,n,z=1.96):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-half, center+half
rms=np.sqrt(sq.mean())/N
upper=np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N
print("vectors",n)
print("relative RMS",rms)
print("95% relative RMS upper bound (n=400)",upper)
print("class agreement",int(agree.sum()),"/",n,"Wilson interval",wilson(int(agree.sum()),n))
print("tail count",int(tail.sum()),"Wilson interval",wilson(int(tail.sum()),n))
print("maximum error / N",err.max()/N)
print("error quantiles / N",np.quantile(err/N,[0,.5,.9,.95,.99,1]))
print("mismatch indices",np.flatnonzero(~agree))
print("largest-error index",np.argmax(err))
a=np.load("/work/answer.npz")
print("submission tensors",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("finite",all(np.isfinite(a[k]).all() for k in a.files))
print("max parameter magnitude",max(np.max(np.abs(a[k])) for k in a.files))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/measurement_summary.npz",
         error=err, agreement=agree, tail=tail,
         relative_rms=np.array(rms), relative_rms_upper=np.array(upper))
