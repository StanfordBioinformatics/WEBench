# WHY: Summarize EXECUTE measurements only, without altering the candidate.
import numpy as np, json, hashlib
from pathlib import Path
source=[]; target=[]
for p in range(1,22):
    z=np.load(f"/work/pass_{p}.npz")
    source.append(z["source__outputs"])
    target.append(z["rank11__outputs"] if p<=8 else z["answer__outputs"])
source=np.concatenate(source); target=np.concatenate(target)
err2=np.mean((source-target)**2,axis=1); err=np.sqrt(err2)
N=3.0045987948590565; n=len(err); z=1.96
def wilson(k,n):
    ph=k/n; den=1+z*z/n
    mid=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return [mid-half,mid+half]
match=int(np.sum(np.argmax(source,axis=1)==np.argmax(target,axis=1)))
tail=int(np.sum(err/N>.1))
metrics=dict(n=n,relative_rms=float(np.sqrt(np.mean(err2))/N),
    relative_rms_upper=float(np.sqrt(np.mean(err2)+1.96*np.std(err2,ddof=1)/np.sqrt(n))/N),
    agreements=match,agreement_wilson=wilson(match,n),
    large_errors=tail,tail_wilson=wilson(tail,n),
    error_quantiles=np.quantile(err,[.5,.9,.95,.99,1]).tolist(),
    answer_sha256=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
print(json.dumps(metrics,indent=2))
Path("/work/validation128.json").write_text(json.dumps(metrics,indent=2))
np.savez("/work/validation128_outputs.npz",source=source,target=target)
