# WHY: Final descriptive summary and integrity audit; no fitting or additional network evaluation.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def load(p):
    return np.load(f"/work/pass_{p}.npz")["source__outputs"]
portrait_passes=list(range(1,7))+list(range(25,51))
L=np.concatenate([load(p) for p in portrait_passes]).reshape(64,8,8)
print("Synthetic portrait mean probabilities (not natural-photo estimates):")
print(softmax(L,axis=-1).mean(0))
print("Synthetic portrait winning-unit counts:")
print(np.stack([np.bincount(L[:,j].argmax(1),minlength=8) for j in range(8)]))
n=sum(load(p).shape[0] for p in range(1,51))
assert n==800
assert all(np.isfinite(load(p)).all() for p in range(1,51))
with np.load("/work/weights_copy.npz") as original:
    unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
with np.load("/work/answer.npz") as z:
    assert z.files==["S"]
    S=z["S"]
    assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
f=S.argmax(1)
assert np.array_equal(f,[5,0,4,1,6,3,7,2])
cycles=[[0,5,3,1],[2,4,6,7]]
for cycle in cycles:
    assert all(f[cycle[i]]==cycle[(i+1)%4] for i in range(4))
audit={"passes":50,"synthetic_samples":n,"weights_unchanged":unchanged,
       "row_maxima":f.tolist(),"cycles":cycles,
       "uncertainty":"No natural photographs supplied; synthetic-to-photo transfer is unverified."}
json.dump(audit,open("/work/final_audit.json","w"),indent=2)
print("FINAL AUDIT:",audit)
