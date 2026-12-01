# WHY: Report validation metrics for a fixed candidate and verify submission integrity, without fitting any weights.
import numpy as np
import hashlib
R=[np.load(f"/work/pass_{i}.npz") for i in range(1,6)]
pred=np.concatenate([r["merged_linear__outputs"] for r in R])
lines=[f"Validation: {len(pred)} independent sequences, T=256; EXECUTE passes 1-5."]
for j,p in enumerate(["A","B"]):
    y=np.concatenate([r[p+"__outputs"] for r in R])
    yh=pred[:,:,4*j:4*j+4]
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        a,b=y[:,sl],yh[:,sl]
        n=np.sum((a-b)**2,axis=(1,2))
        d=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=n.mean()/d.mean()
        se=np.std(n-ratio*d,ddof=1)/(np.sqrt(len(n))*d.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        lines.append(f"{name}_{p}: NRMSE={np.sqrt(ratio):.9f}; 95% upper={upper:.9f}")
    lines.append(f"{p}: max absolute output error={np.max(np.abs(y-yh)):.9f}")
a=np.load("/work/answer.npz")
b=np.load("/work/merged_linear.npz")
assert set(a.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in a.files:
    assert np.array_equal(a[k],b[k])
    assert a[k].dtype==np.float64
    assert np.all(np.isfinite(a[k]))
    assert np.max(np.abs(a[k]))<=1e8
lines.append("Submission tensors are identical to the tested candidate.")
print("\n".join(lines))
open("/work/validation.txt","w").write("\n".join(lines)+"\n")
