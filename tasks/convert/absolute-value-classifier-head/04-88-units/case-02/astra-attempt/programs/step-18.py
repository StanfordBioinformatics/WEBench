# WHY: Aggregate saved EXECUTE results for validation only; candidate parameters remain unchanged.
import numpy as np
ys=[]; ps=[]
for i in range(2,12):
    r=np.load(f"/work/pass_{i}.npz")
    ys.append(r["source__outputs"]); ps.append(r["candidate_rank10__outputs"])
y=np.vstack(ys); p=np.vstack(ps); N=2.46139150146327
err=np.sqrt(np.mean((p-y)**2,axis=1))/N
u=err**2
print("Vectors:",len(err))
print("Relative RMS:",np.sqrt(u.mean()))
print("95% RMS upper estimate:",np.sqrt(u.mean()+1.96*u.std(ddof=1)/np.sqrt(len(u))))
print("Relative error quantiles:",np.quantile(err,[0,.5,.9,.95,.99,1]))
print("Class disagreements:",int((y.argmax(1)!=p.argmax(1)).sum()))
print("Tail count (>0.1):",int((err>.1).sum()))
