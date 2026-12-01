# WHY: Summarize only saved EXECUTE results; verify the submitted weights stayed
# unchanged. No network evaluations or weight fitting occur here.
import numpy as np
import hashlib, json
from pathlib import Path
source=[]; target=[]
for k in range(1,51):
    with np.load(f"/work/pass_{k}.npz") as p:
        source.append(p["source__outputs"])
        target.append(p["answer__outputs"])
ys=np.concatenate(source); yt=np.concatenate(target)
assert ys.shape==yt.shape==(400,12)
N=2.6455384546558784
sq=np.mean((yt-ys)**2,axis=1)
er=np.sqrt(sq)/N
n=len(sq); z=1.96
def wilson(k,n):
    p=k/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(mid-rad),float(mid+rad)
agree=ys.argmax(axis=1)==yt.argmax(axis=1)
tail=er>0.1
report={
    "validation_vectors":n,
    "execute_passes":[1,50],
    "relative_RMS":float(np.sqrt(sq.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(sq.mean()+z*sq.std(ddof=1)/np.sqrt(n))/N),
    "agreement_count":int(agree.sum()),
    "agreement_fraction":float(agree.mean()),
    "agreement_Wilson_95":wilson(int(agree.sum()),n),
    "tail_count":int(tail.sum()),
    "tail_Wilson_95":wilson(int(tail.sum()),n),
    "maximum_relative_vector_error":float(er.max()),
    "relative_error_quantiles":dict(zip(["50%","90%","95%","99%","100%"],
                                  np.quantile(er,[.5,.9,.95,.99,1]).tolist())),
}
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
expected=Path("/work/candidate.sha256").read_text().strip()
assert digest==expected
report["candidate_sha256"]=digest
print(json.dumps(report,indent=2))
print("disagreement calibration indices",np.flatnonzero(~agree))
print("largest-error calibration indices",np.argsort(er)[-5:])
Path("/work/validation_report.json").write_text(json.dumps(report,indent=2))
with np.load("/work/answer.npz") as a:
    print("submission keys",a.files)
    print("dtypes",{k:str(a[k].dtype) for k in a.files})
    print("largest parameter magnitude",max(float(np.max(abs(a[k]))) for k in a.files))
