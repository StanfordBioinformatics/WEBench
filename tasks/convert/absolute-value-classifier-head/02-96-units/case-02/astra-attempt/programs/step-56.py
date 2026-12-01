# WHY: Summarize measured EXECUTE outputs; no network evaluations or weight fitting.
import numpy as np, hashlib, json
N=2.46139150146327
ys=[]; yt=[]
for p in range(1,51):
    R=np.load(f"/work/pass_{p}.npz")
    ys.append(R["source__outputs"])
    yt.append(R["answer__outputs"])
ys=np.concatenate(ys); yt=np.concatenate(yt)
err2=np.mean((yt-ys)**2,axis=1)
err=np.sqrt(err2)
n=len(err)
agree=ys.argmax(axis=1)==yt.argmax(axis=1)
tail=err/N>.1
def wilson(k,n,z=1.96):
    p=k/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-rad),float(mid+rad)]
report={
    "vectors":n,
    "relative_rms":float(np.sqrt(err2.mean())/N),
    "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    "agreement_count":int(agree.sum()),
    "agreement_fraction":float(agree.mean()),
    "agreement_Wilson_95":wilson(agree.sum(),n),
    "tail_count":int(tail.sum()),
    "tail_Wilson_95":wilson(tail.sum(),n),
    "max_relative_error":float(err.max()/N),
    "relative_error_quantiles":np.quantile(err/N,[0,.5,.9,.95,.99,1]).tolist(),
}
print(json.dumps(report,indent=2))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/candidate_sha256.txt").read()
print("candidate unchanged:",digest)
idx=np.load("/work/validation_indices.npy")
assert len(np.unique(idx))==400
print("distinct calibration vectors:",len(np.unique(idx)))
D=np.load("/work/answer.npz")
for k in D.files:
    print(k,D[k].shape,D[k].dtype,"finite",bool(np.isfinite(D[k]).all()))
open("/work/validation_report.json","w").write(json.dumps(report,indent=2))
