# WHY: Aggregate fixed-candidate EXECUTE validation results and compute the task's normalized errors and confidence bounds; verify file integrity without fitting.
import numpy as np, json, hashlib
from pathlib import Path
fixed=json.loads(Path("/work/fixed_candidate.json").read_text())
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
assert digest==fixed["sha256"]
batches=[np.load(f"/work/pass_{i}.npz") for i in range(3,15)]
results={}
for j,p in enumerate(("A","B")):
    y=np.concatenate([b[p+"__outputs"] for b in batches])
    yh=np.concatenate([b["answer__outputs"][:,:,4*j:4*j+4] for b in batches])
    assert np.isfinite(yh).all()
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; err=yh[:,sl]-a
        numerator=np.sum(err**2,axis=(1,2))
        denominator=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/np.sqrt(len(a))/denominator.mean()
        point=np.sqrt(ratio)
        upper=np.sqrt(max(0,ratio+1.96*se))
        results[f"{name}_{p}"]={"point":float(point),"upper95":float(upper)}
        print(f"{name}_{p}: point={point:.8f}, upper95={upper:.8f}",
              "per-output RMSE",np.sqrt(np.mean(err**2,axis=(0,1))),
              "max absolute error",np.max(np.abs(err)))
A=np.load("/work/answer.npz")
print("Candidate unchanged:",digest)
print("Arrays:",[(k,A[k].shape,str(A[k].dtype)) for k in A.files])
print("Finite and within bounds:",all(np.isfinite(A[k]).all() and np.max(np.abs(A[k]))<=1e8 for k in A.files))
Path("/work/validation_metrics.json").write_text(json.dumps({"sequences":60,"passes":[3,14],"metrics":results},indent=2))
