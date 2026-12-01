# WHY: Summarize fixed-candidate EXECUTE measurements and verify file integrity; no network evaluation or fitting.
import numpy as np, hashlib, json
src, tgt = [], []
for p in range(2,18):
    D = np.load(f"/work/pass_{p}.npz")
    src.append(D["source__outputs"])
    tgt.append(D["answer__outputs"])
s, t = np.concatenate(src), np.concatenate(tgt)
k = int(np.sum(s.argmax(1)==t.argmax(1)))
N = len(s)
rel = float(np.linalg.norm(t-s)/np.linalg.norm(s))
z = 1.959963984540054
def wilson_lower(k,n):
    phat=k/n
    return (phat+z*z/(2*n)-z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n)))/(1+z*z/n)
sha = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha == "92c2cfb19e47b73f5b96036000b4c85b98bf9af57203915b4e0cc89b6953c309"
A = np.load("/work/answer.npz")
assert all(A[k].dtype == np.float64 and np.isfinite(A[k]).all() for k in A.files)
report = dict(passes="2-17", practice_samples=N, agreements=k, agreement=k/N,
              relative_logit_rmse=rel, maximum_absolute_logit_error=float(np.abs(t-s).max()),
              wilson_95_lower=float(wilson_lower(k,N)),
              wilson_95_lower_if_perfect=float(wilson_lower(N,N)),
              sha256=sha)
print(json.dumps(report,indent=2))
with open("/work/validation_summary.json","w") as f:
    json.dump(report,f,indent=2)
