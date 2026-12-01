# WHY: Summarize saved EXECUTE outputs only; this does not run or fit a network.
import numpy as np
import hashlib
S0=np.load("/work/pass_1.npz")
T0=np.load("/work/pass_2.npz")
ys=[S0["source__outputs"]]
yt=[T0["answer__outputs"]]
for p in range(3,18):
    D=np.load(f"/work/pass_{p}.npz")
    ys.append(D["source__outputs"])
    yt.append(D["answer__outputs"])
ys=np.concatenate(ys)
yt=np.concatenate(yt)
err=yt-ys
agree=np.argmax(ys,axis=1)==np.argmax(yt,axis=1)
n=len(agree); successes=int(agree.sum()); phat=successes/n
z=1.959963984540054
wilson=(phat+z*z/(2*n)-z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n)))/(1+z*z/n)
rel=float(np.linalg.norm(err)/np.linalg.norm(ys))
print("practice images",n)
print("agreement",successes,n,phat)
print("relative logit RMSE (||target-source|| / ||source||)",rel)
print("absolute RMSE",np.sqrt(np.mean(err**2)))
print("max absolute logit error",np.max(np.abs(err)))
print("95% two-sided Wilson lower bound",wilson)
print("maximum attainable Wilson lower bound with n=128",1/(1+z*z/n))
P=np.load("/work/answer.npz")
print("tensor names",P.files)
print("all float64",all(P[k].dtype==np.float64 for k in P.files))
print("all finite",all(np.isfinite(P[k]).all() for k in P.files))
print("parameter count",sum(P[k].size for k in P.files))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("answer SHA256",digest)
np.savez("/work/validation_summary.npz",agreement=phat,relative_rmse=rel,
         wilson_lower=wilson,n=n,successes=successes)
