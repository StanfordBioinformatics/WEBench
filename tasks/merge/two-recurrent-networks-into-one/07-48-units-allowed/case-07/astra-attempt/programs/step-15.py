# WHY: Compute validation error ratios and delta-method confidence bounds from saved EXECUTE outputs, and verify file integrity.
import numpy as np
import hashlib
res=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
report={}
for j,p in enumerate(("A","B")):
    y=np.concatenate([r[p+"__outputs"] for r in res])
    yh=np.concatenate([r["answer__outputs"][:,:,4*j:4*j+4] for r in res])
    assert np.all(np.isfinite(yh))
    for label,sl in (("E",slice(None)),("F",slice(192,256))):
        yy=y[:,sl]; ee=yh[:,sl]-yy
        numer=np.sum(ee**2,axis=(1,2))
        denom=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numer.mean()/denom.mean()
        se=np.std(numer-ratio*denom,ddof=1)/(np.sqrt(len(y))*denom.mean())
        upper=np.sqrt(max(0.,ratio+1.96*se))
        report[p+"_"+label]=np.array([np.sqrt(ratio),upper])
        print(f"{label}_{p}: NRMSE={np.sqrt(ratio):.9f}, 95% upper={upper:.9f}, sequences={len(y)}")
    print(p,"maximum absolute error",np.max(np.abs(yh-y)))
net=np.load("/work/answer.npz"); baseline=np.load("/work/linear_merge.npz")
assert set(net.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in net.files:
    assert net[k].dtype==np.float64
    assert np.array_equal(net[k],baseline[k])
    assert np.all(np.isfinite(net[k])) and np.max(np.abs(net[k]))<=1e8
print("Candidate unchanged; all arrays float64, finite, and within bounds.")
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/validation_summary.npz",**report)
