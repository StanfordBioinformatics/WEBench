# WHY: Summarize stored EXECUTE results only; no network evaluation or weight fitting.
import numpy as np
import hashlib
rs=[np.load(f"/work/pass_{k}.npz") for k in range(1,51)]
ys=np.concatenate([r["source__outputs"] for r in rs])
yt=np.concatenate([r["answer__outputs"] for r in rs])
hs=np.concatenate([r["source__hidden"] for r in rs])
ht=np.concatenate([r["answer__hidden"] for r in rs])
N=3.0045987948590565
sq=np.mean((yt-ys)**2,axis=1)
err=np.sqrt(sq)
n=len(err)
rms=np.sqrt(sq.mean())/N
rms_upper=np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N
matches=np.argmax(ys,axis=1)==np.argmax(yt,axis=1)
tails=err/N>.1
def wilson(k,n):
    z=1.96
    p=k/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return mid-rad,mid+rad
print("validation vectors:",n)
print("relative RMS:",rms)
print("95% upper RMS bound:",rms_upper)
print("class agreement:",int(matches.sum()),"/",n,"Wilson:",wilson(matches.sum(),n))
print("tail count:",int(tails.sum()),"/",n,"Wilson:",wilson(tails.sum(),n))
print("relative-error quantiles:",np.quantile(err/N,[0,.5,.9,.95,.99,1]))
ids=np.load("/work/design_metadata.npz")["linearized"]
print("minimum replaced-unit activations:",dict(zip(ids.tolist(),hs[:,ids].min(axis=0).tolist())))
print("replaced-unit negative counts:",dict(zip(ids.tolist(),(hs[:,ids]<0).sum(axis=0).tolist())))
print("minimum observed affine-carrier activation:",ht[:,84:].min())
ans=np.load("/work/answer.npz")
print("tensor shapes/dtypes:",{k:(ans[k].shape,str(ans[k].dtype)) for k in ans.files})
print("finite and bounded:",all(np.isfinite(ans[k]).all() and np.abs(ans[k]).max()<=1e12 for k in ans.files))
print("answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/validation_summary.npz",n=n,relative_rms=rms,relative_rms_upper=rms_upper,
         matches=matches.sum(),tails=tails.sum(),relative_errors=err/N)
