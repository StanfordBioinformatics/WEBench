# WHY: Measure the fixed candidate's validation errors from EXECUTE results and verify submission identity; no fitting.
import numpy as np
runs=[np.load(f"/work/pass_{j}.npz") for j in range(1,6)]
report={}
for k,p in enumerate(["A","B"]):
    y=np.concatenate([r[p+"__outputs"] for r in runs])
    yh=np.concatenate([r["shared45__outputs"][:,:,4*k:4*k+4] for r in runs])
    for metric,sl in [("E",slice(None)),("F",slice(192,256))]:
        a,b=y[:,sl],yh[:,sl]
        mean=a.mean(axis=(0,1))
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[f"{metric}_{p}"]=dict(estimate=float(np.sqrt(ratio)),upper95=float(upper))
        print(f"{metric}_{p}: estimate={np.sqrt(ratio):.9f}, upper95={upper:.9f}, max-sequence={np.max(np.sqrt(num/den)):.9f}")
    print(p,"maximum absolute output error",np.max(np.abs(y-yh)),
          "finite outputs",np.isfinite(yh).all())
a=np.load("/work/answer.npz"); b=np.load("/work/shared45.npz")
assert set(a.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for key in a.files:
    assert np.array_equal(a[key],b[key])
    assert a[key].dtype==np.float64 and np.isfinite(a[key]).all()
    assert np.max(np.abs(a[key]))<=1e8
print("Submission is identical to the tested candidate.")
print("Parameter count:",sum(a[k].size for k in a.files))
import json
with open("/work/validation_report.json","w") as f:
    json.dump(dict(sequences=25,passes=list(range(1,6)),metrics=report),f,indent=2)
