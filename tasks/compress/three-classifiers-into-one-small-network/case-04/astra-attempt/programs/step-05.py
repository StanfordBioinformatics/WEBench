# WHY: Build early-layer candidates and compare only coefficient-space factorization errors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
p="/work/weight_compress.py"
s=open(p).read()
s=s.replace(
'''                delta=cen[j][k-1]-maps[j,k-1]@prev_t
                b+=boundary_sum(w,32 if k==2 else 16,1 if k==2 else 2)@delta
                w=np.einsum("oihw,ir->orhw",w,maps[j,k-1])''',
'''                old_offset=boundary_sum(w,32 if k==2 else 16,1 if k==2 else 2)@cen[j][k-1]
                w=np.einsum("oihw,ir->orhw",w,maps[j,k-1])''')
s=s.replace(
'''                w=project_spatial(w,old,(3,3),length=lengths[k])
            Ws.append''',
'''                w=project_spatial(w,old,(3,3),length=lengths[k])
                b+=old_offset-boundary_sum(w,32 if k==2 else 16)@prev_t
            Ws.append''')
open(p,"w").write(s)
from weight_compress import early_layers
A=np.load("/work/source_weights.npz")
for tag,members in [("ens",[0,1,2]),("single0",[0]),("single1",[1]),("single2",[2])]:
    out,maps,shared,cen,cin=early_layers(A,members,terms=2,seed=21)
    save=dict(out)
    save["cin"]=cin
    save["members"]=np.array(members)
    for (j,k),v in maps.items():save[f"map_{j}_{k}"]=v
    for k,v in shared.items():save[f"shared_{k}"]=v
    for j,C in cen.items():
        for k,v in C.items():save[f"center_{j}_{k}"]=v
    np.savez(f"/work/early_{tag}.npz",**save)
