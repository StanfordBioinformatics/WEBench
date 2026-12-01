# WHY: Summarize fixed-candidate EXECUTE measurements and verify submission invariants; no fitting.
import numpy as np
from pathlib import Path
keys=["A__outputs","B__outputs","answer__outputs"]
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,6)]
Z={k:np.concatenate([r[k] for r in runs],axis=0) for k in keys}
summary={}
for p,off in [("A",0),("B",4)]:
    for tag,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=Z[p+"__outputs"][:,sl,:]
        yh=Z["answer__outputs"][:,sl,off:off+4]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        summary[tag+"_"+p]=dict(error=float(np.sqrt(ratio)),upper95=float(upper))
        print(tag+"_"+p,summary[tag+"_"+p])
print("Validation sequences:",len(Z["A__outputs"]),"; length:",Z["A__outputs"].shape[1])
D=np.load("/work/sources.npz"); A=np.load("/work/answer.npz")
assert set(A.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in A.files:
    assert A[k].dtype==np.float64
    assert np.isfinite(A[k]).all() and np.max(abs(A[k]))<=1e8
assert np.array_equal(A["W_ih"].reshape(3,80,8)[:,:64],D["A_W_ih"].reshape(3,64,8))
assert np.array_equal(A["W_hh"].reshape(3,80,80)[:,:64,:64],D["A_W_hh"].reshape(3,64,64))
assert np.count_nonzero(A["W_hh"].reshape(3,80,80)[:,:64,64:])==0
assert np.array_equal(A["b_ih"].reshape(3,80)[:,:64],D["A_b_ih"].reshape(3,64))
assert np.array_equal(A["b_hh"].reshape(3,80)[:,:64],D["A_b_hh"].reshape(3,64))
assert np.array_equal(A["V"][:4,:64],D["A_V"])
assert np.count_nonzero(A["V"][:4,64:])==0
assert np.array_equal(A["c"][:4],D["A_c"])
print("A is structurally unchanged; parameter count:",sum(A[k].size for k in A.files))
import json
Path("/work/validation_summary.json").write_text(json.dumps(summary,indent=2))
