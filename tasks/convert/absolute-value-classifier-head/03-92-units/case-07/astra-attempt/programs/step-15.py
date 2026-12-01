# WHY: Measure error and agreement using only outputs already returned by EXECUTE.
import numpy as np, json
from pathlib import Path
src=[]; dst=[]
for p in range(1,11):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("recorded arrays",z.files)
    src.append(z["source__outputs"]); dst.append(z["answer__outputs"])
src=np.concatenate(src); dst=np.concatenate(dst)
N=2.696576195974192
err2=np.mean((src-dst)**2,axis=1); err=np.sqrt(err2); n=len(err)
agreement=(src.argmax(axis=1)==dst.argmax(axis=1))
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n
    ctr=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(ctr-rad),float(ctr+rad)]
report=dict(passes=[1,10],n=n,relative_rms=float(np.sqrt(err2.mean())/N),
            relative_rms_95_upper=float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
            max_relative_error=float(err.max()/N),
            agreements=int(agreement.sum()),agreement_wilson=wilson(agreement.sum(),n),
            tail_count=int(np.sum(err/N>.1)),tail_wilson=wilson(np.sum(err/N>.1),n))
print(json.dumps(report,indent=2))
Path("/work/validation_80.json").write_text(json.dumps(report,indent=2))
