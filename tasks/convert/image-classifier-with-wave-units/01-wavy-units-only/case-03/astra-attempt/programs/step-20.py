# WHY: Summarize EXECUTE diagnostics only; this does not run a network or modify weights.
import numpy as np
from scipy.stats import norm
from pathlib import Path
import json, hashlib

ys, yt = [], []
for i in range(1,17):
    p = np.load(f"/work/pass_{i}.npz")
    if i == 1:
        print("saved-result keys", p.files)
    ys.append(p["source__outputs"])
    yt.append(p["answer__outputs"])
s, t = np.concatenate(ys), np.concatenate(yt)
err = t-s
n = len(s)
k = int(np.sum(s.argmax(axis=1) == t.argmax(axis=1)))
rmse = float(np.sqrt(np.mean(err**2)))
rrmse = float(rmse/np.sqrt(np.mean(s**2)))
z = norm.ppf(.975)
ph = k/n
wilson = (ph+z*z/(2*n)-z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n)))/(1+z*z/n)
stats = {
    "practice_images": n,
    "agreements": k,
    "agreement": k/n,
    "logit_rmse": rmse,
    "relative_logit_rmse": rrmse,
    "max_absolute_logit_error": float(np.max(np.abs(err))),
    "wilson_95_lower": float(wilson),
    "maximum_possible_wilson_95_lower_at_128": float(128/(128+z*z)),
    "answer_sha256": hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
}
print(json.dumps(stats, indent=2))
print("per-output RMSE", np.sqrt(np.mean(err**2,axis=0)))
print("mismatching practice indices", np.flatnonzero(s.argmax(axis=1)!=t.argmax(axis=1)))
Path("/work/diagnostics.json").write_text(json.dumps(stats,indent=2))
