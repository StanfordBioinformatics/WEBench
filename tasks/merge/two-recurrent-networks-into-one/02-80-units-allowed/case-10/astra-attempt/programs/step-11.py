# WHY: Compute validation error intervals from saved EXECUTE outputs and verify structural invariants; no weights are fitted or changed.
import numpy as np, json
runs=[np.load(f"/work/pass_{k}.npz") for k in range(1,5)]
report={}
for j,p in enumerate(["A","B"]):
    y=np.concatenate([r[p+"__outputs"] for r in runs])
    yh=np.concatenate([r["answer__outputs"][:,:,4*j:4*j+4] for r in runs])
    for label,sl in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        numerator=np.sum((a-b)**2,axis=(1,2))
        denominator=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/(np.sqrt(len(a))*denominator.mean())
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        report[label+"_"+p]={"error":float(np.sqrt(ratio)),"upper95":float(upper)}
        print(label+"_"+p,report[label+"_"+p])
C=np.load("/work/answer.npz"); S=np.load("/work/sources.npz")
assert np.array_equal(C["W_ih"].reshape(3,80,8)[:,:64],S["A_W_ih"].reshape(3,64,8))
assert np.array_equal(C["W_hh"].reshape(3,80,80)[:,:64,:64],S["A_W_hh"].reshape(3,64,64))
assert np.count_nonzero(C["W_hh"].reshape(3,80,80)[:,:64,64:])==0
assert np.array_equal(C["b_ih"].reshape(3,80)[:,:64],S["A_b_ih"].reshape(3,64))
assert np.array_equal(C["b_hh"].reshape(3,80)[:,:64],S["A_b_hh"].reshape(3,64))
assert np.array_equal(C["V"][:4,:64],S["A_V"])
assert np.count_nonzero(C["V"][:4,64:])==0
assert np.array_equal(C["c"][:4],S["A_c"])
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e8 for a in C.values())
print("A retained exactly; all tensors float64, finite, and within bounds.")
print("Parameter count:",sum(a.size for a in C.values()))
with open("/work/validation_report.json","w") as f:
    json.dump({"sequences":20,"passes":[1,2,3,4],"metrics":report},f,indent=2)
