# WHY: Correct the SVD factor orientation using source weights only; an absolute-value unit is not invariant to flipping its output coefficient.
import numpy as np
from pathlib import Path
B=np.c_[W["src_W"],W["src_b"]]
manifest=np.load("/work/design_manifest.npz")
merge=manifest["merge"].astype(int)
for name in ["box","bias"]:
    r=dict(np.load(f"/work/candidate_{name}.npz"))
    offset=84-len(merge)
    flips=[]
    for k,(i,j,sgn) in enumerate(merge):
        col=offset+k
        v=np.r_[r["V"][col],r["d"][col]]
        if v@B[i]<0:
            r["V"][col]*=-1
            r["d"][col]*=-1
            r["C"][:,col]*=-1
            flips.append((int(i),int(j)))
        v=np.r_[r["V"][col],r["d"][col]]
        assert v@B[i]>0 and v@(sgn*B[j])>0
        expected=.5*(W["src_A"][:,i]*np.linalg.norm(B[i])+W["src_A"][:,j]*np.linalg.norm(B[j]))
        assert r["C"][:,col]@expected>0
    np.savez(f"/work/candidate_{name}_v2.npz",**r)
    print(name,"corrected pairs",flips)
Path("/work/answer.npz").write_bytes(Path("/work/candidate_box_v2.npz").read_bytes())
