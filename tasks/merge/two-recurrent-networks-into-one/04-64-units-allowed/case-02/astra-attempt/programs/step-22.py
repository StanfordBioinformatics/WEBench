# WHY: Measure validation errors and confidence bounds from EXECUTE results only; verify the fixed artifact without fitting.
import numpy as np
import json
R = [np.load(f"/work/pass_{i}.npz") for i in range(1,17)]
yh = np.concatenate([r["answer__outputs"] for r in R])
summary = {}
for j,p in enumerate(["A","B"]):
    y = np.concatenate([r[p+"__outputs"] for r in R])
    assert np.isfinite(y).all() and np.isfinite(yh).all()
    for label,sl in [("E",slice(None)),("F",slice(192,None))]:
        truth = y[:,sl]
        pred = yh[:,sl,4*j:4*j+4]
        mean = truth.mean(axis=(0,1))
        num = np.sum((pred-truth)**2,axis=(1,2))
        den = np.sum((truth-mean)**2,axis=(1,2))
        ratio = num.mean()/den.mean()
        se = np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        err = float(np.sqrt(ratio))
        upper = float(np.sqrt(max(0,ratio+1.96*se)))
        summary[f"{label}_{p}"] = {"error":err,"upper95":upper}
        print(f"{label}_{p}: error={err:.9f}; 95% upper={upper:.9f}; gate=0.05")
        print("  maximum sequence normalized error:",float(np.sqrt(np.max(num/den))))
answer = np.load("/work/answer.npz")
initial = np.load("/work/linear_merge.npz")
assert set(answer.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(np.array_equal(answer[k],initial[k]) for k in answer.files)
assert all(answer[k].dtype==np.float64 and np.isfinite(answer[k]).all()
           and np.abs(answer[k]).max() <= 1e8 for k in answer.files)
print("64 independent sequences, each 256 steps; answer unchanged since construction.")
print("Parameter count:",sum(answer[k].size for k in answer.files))
with open("/work/validation_summary.json","w") as f:
    json.dump(summary,f,indent=2)
