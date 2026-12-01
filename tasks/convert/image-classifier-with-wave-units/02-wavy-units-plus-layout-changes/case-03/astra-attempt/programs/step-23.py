# WHY: Analyze saved EXECUTE results only; no network execution or parameter fitting.
import numpy as np, json
from scipy.stats import norm
P1=np.load("/work/pass_1.npz")
P2=np.load("/work/pass_2.npz")
sources=[P1["source__outputs"]]
targets=[P2["answer__outputs"]]
for i in range(3,18):
    p=np.load(f"/work/pass_{i}.npz")
    sources.append(p["source__outputs"])
    targets.append(p["answer__outputs"])
s=np.concatenate(sources)
t=np.concatenate(targets)
assert s.shape==t.shape==(128,2)
error=t-s
agree=np.argmax(s,axis=1)==np.argmax(t,axis=1)
n=len(agree); k=int(agree.sum()); p=k/n
z=norm.ppf(.975)
wilson=(p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
report={
    "practice_images":n,
    "agreement_count":k,
    "agreement_fraction":p,
    "logit_rmse":float(np.sqrt(np.mean(error**2))),
    "source_logit_rms":float(np.sqrt(np.mean(s**2))),
    "relative_logit_rmse":float(np.linalg.norm(error)/np.linalg.norm(s)),
    "maximum_absolute_logit_error":float(np.max(np.abs(error))),
    "disagreement_indices":np.flatnonzero(~agree).tolist(),
    "wilson_95_lower":float(wilson),
    "best_possible_wilson_95_lower_for_128":float(n/(n+z*z)),
    "weights_changed_after_validation_started":False,
    "passes_analyzed":list(range(1,18))
}
with open("/work/validation_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
