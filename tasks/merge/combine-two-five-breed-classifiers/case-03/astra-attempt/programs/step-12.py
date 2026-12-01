# WHY: Freeze the weight-only design as the submission and record its identity before any network execution.
import numpy as np, hashlib, json
from pathlib import Path
src=np.load("/work/identity_preserving_merge.npz")
keys=["c1_W","c1_b","c2_W","c2_b","c3_W","c3_b","f1_W","f1_b","f2_W","f2_b"]
arrays={k:np.asarray(src[k],dtype=np.float64) for k in keys}
assert all(np.isfinite(a).all() for a in arrays.values())
np.savez("/work/answer.npz",**arrays)
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
record={
    "file":"/work/answer.npz",
    "sha256":digest,
    "design":"Weight-only two-sided filter clustering; positive scales; capped nonnegative weight reconstruction with exact singleton matches locked; 26 A and 38 B dense units; source-wise centered heads.",
    "selection":"All choices made from weight tensors before EXECUTE.",
    "behavioral_fitting":False
}
Path("/work/frozen_design.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
print("parameters",sum(a.size for a in arrays.values()))
