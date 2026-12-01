# WHY: Compute validation statistics solely from saved EXECUTE outputs; no network evaluation or parameter changes.
import numpy as np
ys=[]; ps=[]
for i in range(2,22):
    r=np.load(f"/work/pass_{i}.npz")
    ys.append(r["source__outputs"]); ps.append(r["candidate_rank10__outputs"])
y=np.vstack(ys); p=np.vstack(ps); N=2.46139150146327
err=np.sqrt(np.mean((p-y)**2,axis=1))/N
n=len(err); u=err**2
def wilson(k,n):
    z=1.96; ph=k/n; den=1+z*z/n
    mid=(ph+z*z/(2*n))/den
    rad=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return mid-rad,mid+rad
matches=int((y.argmax(1)==p.argmax(1)).sum())
tails=int((err>.1).sum())
print("Vectors:",n)
print("Relative RMS:",np.sqrt(u.mean()))
print("95% RMS upper estimate:",np.sqrt(u.mean()+1.96*u.std(ddof=1)/np.sqrt(n)))
print("Relative error quantiles:",np.quantile(err,[0,.5,.9,.95,.99,1]))
print("Matches:",matches,"Wilson interval:",wilson(matches,n))
print("Tail count:",tails,"Wilson interval:",wilson(tails,n))
