# WHY: Compute validation metrics from saved executions and verify submission integrity; no fitting or network evaluation.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
Y=np.concatenate([p["linear_shared__outputs"] for p in runs],axis=0)
metrics={}
for j,source in enumerate(["A","B"]):
    target=np.concatenate([p[source+"__outputs"] for p in runs],axis=0)
    pred=Y[:,:,4*j:4*j+4]
    for gate,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=target[:,sl]; yh=pred[:,sl]
        mu=y.mean(axis=(0,1),keepdims=True)
        a=np.sum((yh-y)**2,axis=(1,2))
        b=np.sum((y-mu)**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/(np.sqrt(len(a))*b.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        metrics[f"{gate}_{source}"]=np.array([np.sqrt(ratio),upper])
        print(f"{gate}_{source}: estimate={np.sqrt(ratio):.9f}, upper95={upper:.9f}, "
              f"max_abs_error={np.max(np.abs(yh-y)):.9f}")
A=np.load("/work/answer.npz")
C=np.load("/work/linear_shared.npz")
print("Sequences:",Y.shape[0],"length:",Y.shape[1])
print("Submission equals tested candidate:",all(np.array_equal(A[k],C[k]) for k in A.files))
for k in A.files:
    a=A[k]
    print(k,a.shape,a.dtype,"finite",np.isfinite(a).all(),"maxabs",np.max(abs(a)))
np.savez("/work/validation_metrics.npz",**metrics)
