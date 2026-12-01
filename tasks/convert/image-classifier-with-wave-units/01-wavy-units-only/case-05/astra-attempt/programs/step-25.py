# WHY: Summarize only saved EXECUTE measurements, including the stated confidence criterion.
import numpy as np
from scipy.stats import norm
import hashlib, json

cal = np.load("/work/calibration_comparison.npz")
batches = np.load("/work/validation_batches.npy")
vs, vt = [], []
for p in range(5,17):
    r = np.load(f"/work/pass_{p}.npz")
    vs.append(r["source__outputs"])
    vt.append(r["answer__outputs"])
vs,vt = np.concatenate(vs),np.concatenate(vt)
source = np.concatenate([cal["source"],vs])
target = np.concatenate([cal["target"],vt])
indices = np.concatenate([cal["indices"],batches.ravel()])
order = np.argsort(indices)
source,target,indices = source[order],target[order],indices[order]
assert np.array_equal(indices,np.arange(128))

def metrics(s,t):
    n = len(s)
    k = int(np.sum(s.argmax(1)==t.argmax(1)))
    z = norm.ppf(.975)
    p = k/n
    wilson = (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
    return {"n":n,"agreements":k,"relative_logit_rmse":float(np.linalg.norm(t-s)/np.linalg.norm(s)),
            "logit_rmse":float(np.sqrt(np.mean((t-s)**2))),
            "max_absolute_logit_error":float(np.max(np.abs(t-s))),
            "wilson_95_lower":float(wilson)}

report = {"unused_practice_validation":metrics(vs,vt),
          "all_practice":metrics(source,target)}
report["artifact_sha256"] = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print(json.dumps(report,indent=2))
print("Maximum possible two-sided 95% Wilson lower bound at n=128:",
      128/(128+norm.ppf(.975)**2))
print("Maximum possible one-sided 95% Wilson lower bound at n=128:",
      128/(128+norm.ppf(.95)**2))
with open("/work/measurement_report.json","w") as f:
    json.dump(report,f,indent=2)
np.savez("/work/practice_comparison.npz",indices=indices,source=source,target=target)
