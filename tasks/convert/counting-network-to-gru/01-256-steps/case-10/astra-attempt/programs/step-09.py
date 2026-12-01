# WHY: Measure errors using only outputs returned by EXECUTE; no network runs or fitting.
import numpy as np, hashlib
all_errors=[]
for p in [1,2]:
    d=np.load(f"/work/pass_{p}.npz")
    print("Pass",p,"keys",d.files)
    e=d["answer__outputs"]-d["source__outputs"]
    a=np.abs(e)
    all_errors.append(e)
    print("Maximum absolute error:",float(a.max()))
    print("Per output:",a.max(axis=(0,1)).tolist())
    print("Per sequence:",a.max(axis=(1,2)).tolist())
    print("Steps exceeding 1e-4:",int(np.any(a>1e-4,axis=2).sum()))
e=np.concatenate(all_errors)
print("Combined maximum:",float(np.abs(e).max()))
print("Combined RMS:",float(np.sqrt(np.mean(e*e))))
with open("/work/answer.npz","rb") as f:
    print("Answer SHA256:",hashlib.sha256(f.read()).hexdigest())
