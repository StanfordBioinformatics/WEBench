# WHY: Analyze fixed-candidate robustness using EXECUTE outputs; no network is run and no weights are modified.
import numpy as np
import json
from pathlib import Path

data = np.load("/work/stress_inputs.npz")
Z, idx = data["inputs"], data["original_indices"]
cal = np.load("/work/cal_recordings.npz")
def read_pair(first, name, kind):
    return np.concatenate([np.load(f"/work/pass_{j}.npz")[name+"__"+kind] for j in (first, first+1)])
T = read_pair(43, "source", "outputs")
TD = read_pair(43, "source", "decoded")
rt = ((TD-Z)**2).sum(axis=1)
def kl(S,T):
    dm = S[:,:8]-T[:,:8]
    dl = S[:,8:]-T[:,8:]
    return (np.expm1(-dl)+dm*dm*np.exp(-S[:,8:])+dl).sum(axis=1)/16
report = {}
for name, first in [("moment_precision",45),("moment_robust",47),("moment35",49)]:
    S = read_pair(first,name,"outputs")
    SD = read_pair(first,name,"decoded")
    K = kl(S,T)
    K0 = kl(cal[name+"__outputs"][idx],cal["source__outputs"][idx])
    delta = ((SD-Z)**2).sum(axis=1)-rt
    stats = {
        "stress_K_mean":float(K.mean()),
        "stress_K_p95":float(np.quantile(K,.95)),
        "stress_K_max":float(K.max()),
        "stress_K_mean_upper64_not_used":None,
        "corresponding_clean_K_mean":float(K0.mean()),
        "stress_K_increment":float((K-K0).mean()),
        "deterministic_reconstruction_deterioration":float(delta.mean()/rt.mean()),
        "deterministic_reconstruction_upper95":float((delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(32))/rt.mean())
    }
    report[name] = stats
    print(name, stats)
Path("/work/stress_report.json").write_text(json.dumps(report, indent=2))
