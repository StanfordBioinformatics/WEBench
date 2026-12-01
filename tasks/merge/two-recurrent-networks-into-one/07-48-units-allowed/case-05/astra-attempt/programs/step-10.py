# WHY: Report validation statistics from EXECUTE results and verify the unchanged submission.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
pred=np.concatenate([p["shared15__outputs"] for p in P])
for source,offset in (("A",0),("B",4)):
    truth=np.concatenate([p[source+"__outputs"] for p in P])
    for metric,sl in (("E",slice(None)),("F",slice(192,256))):
        y=truth[:,sl]; yh=pred[:,sl,offset:offset+4]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(ratio+1.96*se)
        print(f"{metric}_{source}: estimate={np.sqrt(ratio):.9f}, upper95={upper:.9f}, sequences={len(num)}")
A=np.load("/work/answer.npz"); C=np.load("/work/shared15.npz")
assert set(A.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in A.files:
    assert np.array_equal(A[k],C[k])
    assert A[k].dtype==np.float64
    assert np.all(np.isfinite(A[k])) and np.max(np.abs(A[k]))<=1e8
print("Submission equals the validated candidate.")
print("Parameter count:",sum(a.size for a in A.values()))
