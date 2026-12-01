# WHY: Finalize the candidate selected solely by weight errors and bound numerical magnitudes without evaluating any input.
import json, shutil, numpy as np
from pathlib import Path
reports=json.loads(Path("/work/rescaled_reports.json").read_text())
scores={name:sum(r[f"c{i}"]["relative_weight_error"]**2 for i in range(1,5))
        for name,r in reports.items()}
chosen=min(scores,key=scores.get)
shutil.copyfile(f"/work/{chosen}_rescaled.npz","/work/answer.npz")
A=np.load("/work/answer.npz")
expected={
    "c1_w":(16,3,5,5),"c1_b":(16,),
    "c2_w":(32,16,3,3),"c2_b":(32,),
    "c3_w":(48,32,3,3),"c3_b":(48,),
    "c4_w":(64,48,3,3),"c4_b":(64,),
    "fc_w":(10,64),"fc_b":(10,)
}
assert set(A.files)==set(expected)
for k,shape in expected.items():
    assert A[k].shape==shape and A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
assert sum(A[k].size for k in A.files)==48090
print("Selected:",chosen,"weight-only objective:",scores[chosen])
print("Tensor count:",len(A.files),"parameter count:",sum(A[k].size for k in A.files))

# Global triangle-inequality bounds. These are not values at any chosen input.
bound=100.
roundoff=2.**-24
bounds={}
for layer in ["c1","c2","c3","c4","fc"]:
    w=A[layer+"_w"].astype(np.float32).astype(np.float64)
    b=A[layer+"_b"].astype(np.float32).astype(np.float64)
    rows=w.reshape(len(w),-1)
    n=rows.shape[1]
    gamma=(2*n+2)*roundoff/(1-(2*n+2)*roundoff)
    bound=float(np.max(np.sum(np.abs(rows),axis=1)*bound+np.abs(b)))*(1+gamma)
    if layer=="c4":
        bound*=1/(1-64*roundoff)  # conservative GAP summation allowance
    bounds[layer]=bound
    print(layer,"global absolute-value bound:",bound)
assert bound < np.finfo(np.float32).max/1e6
Path("/work/final_design.json").write_text(json.dumps({
    "selected":chosen,
    "selection_measurement":"build_rescaled.py coefficient-error reports",
    "weight_objective":scores[chosen],
    "global_magnitude_bounds":bounds,
    "network_evaluations":0,
    "photo_agreement":"unmeasured",
    "uncertainties":["omitted attention","folded nonlinear layers","single-member proxy for ensemble"]
},indent=2))
