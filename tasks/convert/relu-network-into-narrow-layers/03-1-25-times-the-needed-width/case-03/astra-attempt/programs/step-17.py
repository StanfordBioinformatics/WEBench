# WHY: Summarize only outputs already returned by EXECUTE; no networks are run or fitted.
import numpy as np, hashlib
sources=[]; targets=[]
for i in range(1,11):
    p=np.load(f"/work/pass_{i}.npz")
    if i==1: print("EXECUTE archive keys:",p.files)
    sources.append(p["source__outputs"])
    targets.append(p["answer__outputs"])
s=np.concatenate(sources); t=np.concatenate(targets)
err=abs(t-s); normalized=err/np.maximum(1,abs(s))
labels=np.load("/work/diagnostic_labels.npy")
print("Total diagnostic points:",len(s))
print("Maximum absolute error:",float(err.max()))
print("Maximum normalized error:",float(normalized.max()))
print("All diagnostic gates met:",bool(np.all(normalized<=1e-5)))
for label in sorted(set(labels)):
    print(label, "count",int(np.sum(labels==label)),
          "maximum absolute error",float(err[labels==label].max()))
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/diagnostic_summary.npz",absolute_error=err,normalized_error=normalized)
