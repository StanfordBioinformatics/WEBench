# WHY: Summarize EXECUTE outputs only; no network evaluation, fitting, or weight changes.
import numpy as np
import json, hashlib
from scipy.stats import norm

teacher=[]
target=[]
for i in range(1,17):
    p=np.load(f"/work/pass_{i}.npz")
    if i==1:
        print("Saved output keys:",p.files)
    teacher.append(p["source__outputs"])
    target.append(p["answer__outputs"])
teacher=np.concatenate(teacher)
target=np.concatenate(target)
error=target-teacher
matches=np.argmax(teacher,axis=1)==np.argmax(target,axis=1)
N=len(matches)
phat=float(matches.mean())
z=float(norm.ppf(0.975))
lower=(phat+z*z/(2*N)-z*np.sqrt(phat*(1-phat)/N+z*z/(4*N*N)))/(1+z*z/N)
summary={
    "samples":N,
    "agreement_count":int(matches.sum()),
    "agreement":phat,
    "logit_rmse":float(np.sqrt(np.mean(error**2))),
    "relative_logit_rmse":float(np.sqrt(np.sum(error**2)/np.sum(teacher**2))),
    "maximum_absolute_logit_error":float(np.max(np.abs(error))),
    "wilson_95_two_sided_lower":float(lower),
    "maximum_possible_wilson_95_two_sided_lower_at_128":float(128/(128+z*z)),
    "maximum_possible_wilson_95_one_sided_lower_at_128":float(128/(128+norm.ppf(0.95)**2)),
    "answer_sha256":hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
}
print(json.dumps(summary,indent=2))
with open("/work/validation_summary.json","w") as f:
    json.dump(summary,f,indent=2)
A=np.load("/work/answer.npz")
print("All weights finite float64:",all(A[k].dtype==np.float64 and np.isfinite(A[k]).all() for k in A.files))
