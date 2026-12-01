# WHY: Summarize EXECUTE results only; no network evaluation or parameter selection.
import numpy as np
from scipy.stats import norm
sources, targets = [], []
for i in range(1,17):
    with np.load(f"/work/pass_{i}.npz") as P:
        if i == 1:
            print("Saved result keys:",P.files)
        sources.append(P["source__outputs"])
        targets.append(P["answer__outputs"])
s, t = np.concatenate(sources), np.concatenate(targets)
err = t-s
agree = np.argmax(s,axis=1)==np.argmax(t,axis=1)
n, count = len(agree), int(agree.sum())
z = norm.ppf(0.975)
p = count/n
lower = (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
print("Agreement:",count,"/",n,"=",p)
print("Disagreement indices:",np.flatnonzero(~agree))
print("RMSE:",np.sqrt(np.mean(err**2)))
print("Source RMS:",np.sqrt(np.mean(s**2)))
print("Relative RMSE (source-RMS normalization):",np.linalg.norm(err)/np.linalg.norm(s))
print("Maximum absolute logit error:",np.max(np.abs(err)))
print("95% two-sided Wilson lower bound:",lower)
print("Wilson lower bound even for 128/128:",1/(1+z*z/128))
np.savez("/work/validation_summary.npz",source=s,target=t,agreement=agree,
         relative_rmse=np.linalg.norm(err)/np.linalg.norm(s),wilson_lower=lower)
