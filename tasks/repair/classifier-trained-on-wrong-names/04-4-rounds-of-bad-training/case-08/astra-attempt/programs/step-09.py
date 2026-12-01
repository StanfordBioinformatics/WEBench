# WHY: Save the selected analytic repair in the exact submission schema and verify its weight-level invariants.
import numpy as np
from pathlib import Path
src=np.load("/work/reverse_drift.npz")
answer={k:np.array(src[k],dtype=np.float64,copy=True) for k in ["U1","V1","U2","V2"]}
np.savez("/work/answer.npz",**answer)
expected={"U1":(128,12),"V1":(129,12),"U2":(12,12),"V2":(129,12)}
for k,shape in expected.items():
    assert answer[k].shape==shape
    assert answer[k].dtype==np.float64
    assert np.isfinite(answer[k]).all()
assert sum(v.size for v in answer.values())==4776
D1=answer["U1"]@answer["V1"].T
D2=answer["U2"]@answer["V2"].T
r=np.load("/work/reverse_drift_stats.npz")["r"]
P=np.eye(12)-np.outer(r,r)
print("file",Path("/work/answer.npz").stat().st_size,"bytes")
print("keys",list(answer),"submitted numbers",sum(v.size for v in answer.values()))
print("ranks",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("edit Frobenius norms",np.linalg.norm(D1),np.linalg.norm(D2))
print("other output-contrast edit residual",np.linalg.norm(P@D2))
print("fc1 common-input edit residual",np.max(abs(D1-D1[:,:1])))
Anew=W["fc1_w"]+D1[:,:128]
Bnew=W["fc2_w"]+D2[:,:128]
print("repaired relabel contrast norm",np.linalg.norm(r@Bnew))
print("repaired common-input coupling",(r@Bnew)@Anew.mean(1))
print("Only fc1/fc2 edits are submitted; convolutions and attention are untouched.")
