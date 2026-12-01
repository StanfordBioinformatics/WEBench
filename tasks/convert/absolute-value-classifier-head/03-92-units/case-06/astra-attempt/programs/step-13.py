# WHY: Measure validation errors from saved EXECUTE outputs only; leave all submitted weights unchanged.
import numpy as np, json, hashlib
from pathlib import Path
source=[]; target=[]
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    source.append(z["source__outputs"])
    target.append(z["answer__outputs"])
source=np.concatenate(source); target=np.concatenate(target)
N=2.140378189708433
err2=np.mean((target-source)**2,axis=1)
relative=np.sqrt(err2)/N
n=len(err2)
agree=np.argmax(target,axis=1)==np.argmax(source,axis=1)
tail=relative>.1
def wilson(k,n):
    zz=1.96**2; p=k/n
    center=(p+zz/(2*n))/(1+zz/n)
    radius=1.96*np.sqrt(p*(1-p)/n+zz/(4*n*n))/(1+zz/n)
    return [float(center-radius),float(center+radius)]
summary={
    "execute_passes":list(range(1,9)),
    "vectors":n,
    "absolute_RMS":float(np.sqrt(err2.mean())),
    "relative_RMS":float(np.sqrt(err2.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    "maximum_relative_per_vector_error":float(relative.max()),
    "class_agreements":int(agree.sum()),
    "class_agreement_Wilson":wilson(int(agree.sum()),n),
    "tail_count":int(tail.sum()),
    "tail_Wilson":wilson(int(tail.sum()),n),
    "answer_sha256":hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
}
print(json.dumps(summary,indent=2))
Path("/work/validation_summary.json").write_text(json.dumps(summary,indent=2))
a=np.load("/work/answer.npz")
assert set(a.files)=={"V","d","C","e"}
for k,shape in {"V":(92,128),"d":(92,),"C":(12,92),"e":(12,)}.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.max(abs(a[k]))<=1e12
print("Local format assertions passed; weights unchanged.")
