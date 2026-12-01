# WHY: Aggregate saved validation results, compute the specified confidence estimates, and verify the unchanged submission file.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
metrics={}
for p,off in (("A",0),("B",4)):
    y=np.concatenate([d[p+"__outputs"] for d in runs])
    yh=np.concatenate([d["linear16__outputs"][:,:,off:off+4] for d in runs])
    for label,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]
        e=yh[:,sl]-a
        numerator=np.sum(e**2,axis=(1,2))
        denominator=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/(np.sqrt(len(a))*denominator.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        metrics[label+"_"+p]=(float(np.sqrt(ratio)),float(upper))
        print(label+"_"+p, "estimate %.9f; upper95 %.9f" % metrics[label+"_"+p])
a=np.load("/work/answer.npz")
tested=np.load("/work/linear16.npz")
assert set(a.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(np.array_equal(a[k],tested[k]) for k in a.files)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e8 for k in a.files)
print("Unchanged tested candidate; parameter count:",sum(a[k].size for k in a.files))
print("Largest validation confidence upper bound:",max(v[1] for v in metrics.values()))
with open("/work/validation_summary.txt","w") as f:
    f.write("Fixed weight-only 16-dimensional shared filter; 29 retained nonlinear units; 19 zero units.\n")
    f.write("EXECUTE passes 1-4, 20 independent sequences of length 256.\n")
    f.write(repr(metrics)+"\n")
