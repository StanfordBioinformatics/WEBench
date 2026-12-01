# WHY: Finalize the donor-reference analytic repair and verify its schema, finite values, ranks, and preserved weight contrasts.
import numpy as np
import json
from pathlib import Path
D=np.load("/work/supplied_weights.npz")
E=np.load("/work/repair_donor.npz")
keys=["U1","V1","U2","V2"]
answer={k:np.array(E[k],dtype=np.float64,copy=True) for k in keys}
np.savez("/work/answer.npz",**answer)
delta1=answer["U1"]@answer["V1"].T
delta2=answer["U2"]@answer["V2"].T
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
preservation=[]
for g in groups:
    preservation.append({
        "group":g,
        "group_mean_edit_max":float(np.abs(delta2[g].mean(0)).max()),
        "donor_difference_edit_max":float(np.max(np.abs(delta2[g[:3]]-delta2[g[0]])))
    })
assert all(np.isfinite(v).all() and v.dtype==np.float64 for v in answer.values())
assert [answer[k].shape for k in keys]==[(128,12),(129,12),(12,12),(129,12)]
assert sum(v.size for v in answer.values())==4776
print("file",Path("/work/answer.npz").stat().st_size,"bytes")
print("shapes/dtypes",{k:(v.shape,str(v.dtype)) for k,v in answer.items()})
print("edit ranks",np.linalg.matrix_rank(delta1),np.linalg.matrix_rank(delta2))
print("preserved contrasts",preservation)
print("edit Frobenius norms",np.linalg.norm(delta1),np.linalg.norm(delta2))
notes={
 "design":"Coupled inverse of the common relabel contrast and fc1 row-mean drift; variance reference from six within-donor contrasts.",
 "calibration":"Weights only. First-layer bias drift multiplier is its partial weight-statistic coefficient on fc1 row means.",
 "measurements":"Head spectra and geometry; contrast scales; coupled inverse moments; residual polynomial correlations; algebraic edit verification.",
 "network_execution_passes":0,
 "uncertainty":"Healthy-head reconstruction is heuristic. No photographs, behavioral tests, or accuracy measurements were available."
}
Path("/work/repair_design.json").write_text(json.dumps(notes,indent=2))
