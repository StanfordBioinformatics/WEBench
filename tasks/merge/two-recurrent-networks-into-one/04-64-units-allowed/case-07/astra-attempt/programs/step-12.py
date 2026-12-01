# WHY: Aggregate validation errors without fitting, and verify submission integrity.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,6)]
Yhat=np.concatenate([r["shared_linear__outputs"] for r in runs])
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    Y=np.concatenate([r[p+"__outputs"] for r in runs])
    for label,ts in [("E",slice(None)),("F",slice(192,256))]:
        y=Y[:,ts]; pred=Yhat[:,ts,sl]
        mean=y.mean(axis=(0,1))
        num=np.sum((pred-y)**2,axis=(1,2))
        den=np.sum((y-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(f"{label}_{p}: estimate={np.sqrt(ratio):.9f}, 95% upper={np.sqrt(max(0,ratio+1.96*se)):.9f}, n={len(num)}")
a=np.load("/work/answer.npz")
tested=np.load("/work/shared_linear.npz")
assert set(a.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in a.files:
    assert a[k].dtype==np.float64
    assert np.array_equal(a[k],tested[k])
    assert np.all(np.isfinite(a[k])) and np.max(abs(a[k]))<=1e8
print("Submission is identical to the tested candidate.")
print("Parameter count:",sum(a[k].size for k in a.files))
print("All measured outputs finite:",bool(np.all(np.isfinite(Yhat))))
