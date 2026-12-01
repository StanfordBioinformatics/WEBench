# WHY: Analyze fixed-candidate validation data returned by EXECUTE, without evaluating networks or changing weights.
import numpy as np
y=[]; p=[]
for i in range(2,32):
    r=np.load(f"/work/pass_{i}.npz")
    y.append(r["source__outputs"]); p.append(r["candidate_rank10__outputs"])
y=np.vstack(y); p=np.vstack(p); N=2.46139150146327
err=np.sqrt(np.mean((p-y)**2,axis=1))/N
n=len(err); u=err**2
print("Vectors:",n)
print("Relative RMS:",np.sqrt(u.mean()))
print("95% RMS upper estimate:",np.sqrt(u.mean()+1.96*u.std(ddof=1)/np.sqrt(n)))
print("Relative error quantiles:",np.quantile(err,[0,.5,.9,.95,.99,1]))
print("Class disagreements:",int((y.argmax(1)!=p.argmax(1)).sum()))
print("Tail count (>0.1):",int((err>.1).sum()))
