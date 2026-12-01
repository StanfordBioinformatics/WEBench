# WHY: Aggregate already-returned validation results, verify the frozen artifact,
# and calculate confidence bounds; no weights are changed.
import numpy as np, hashlib, json
from scipy.stats import norm
p0 = np.load("/work/validation_0_15.npz")
sources, targets = [p0["source"]], [p0["target"]]
for i in range(3,17):
    p = np.load(f"/work/pass_{i}.npz")
    sources.append(p["source__outputs"])
    targets.append(p["answer__outputs"])
ys, yt = np.concatenate(sources), np.concatenate(targets)
same = ys.argmax(1)==yt.argmax(1)
n, successes = len(same), int(same.sum())
z = norm.ppf(.975)
def wilson_lower(k,n):
    p=k/n
    return (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
metrics = {
    "samples":n, "agreements":successes, "agreement":float(same.mean()),
    "relative_logit_rmse":float(np.linalg.norm(yt-ys)/np.linalg.norm(ys)),
    "absolute_logit_rmse":float(np.sqrt(np.mean((yt-ys)**2))),
    "max_absolute_logit_error":float(np.max(np.abs(yt-ys))),
    "wilson_lower_95":float(wilson_lower(successes,n)),
    "maximum_possible_wilson_lower_95_at_128":float(wilson_lower(128,128))
}
print(json.dumps(metrics,indent=2))
print("disagreement indices:",np.where(~same)[0])
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==json.load(open("/work/frozen_candidate.json"))["sha256"]
print("Frozen artifact unchanged:",sha)
a=np.load("/work/answer.npz")
s=np.load("/work/source_arrays.npz")
assert np.array_equal(a["w2"],np.repeat(np.repeat(s["source_w2"],2,2),2,3)/4)
assert all(np.isfinite(a[k]).all() and a[k].dtype==np.float64 for k in a.files)
np.savez("/work/validation_all.npz",source=ys,target=yt)
json.dump(metrics,open("/work/validation_metrics.json","w"),indent=2)
