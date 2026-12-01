# WHY: Identify input-driven versus autonomous units and inspect their exact weight structure.
import numpy as np
d=np.load("/work/sources.npz")
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for p in ("A","B"):
    wi=d[p+"_W_ih"].reshape(3,64,8)
    wh=d[p+"_W_hh"].reshape(3,64,64)
    bi=d[p+"_b_ih"].reshape(3,64); bh=d[p+"_b_hh"].reshape(3,64)
    driven=np.flatnonzero(np.any(wi!=0,axis=(0,2)))
    auto=np.setdiff1d(np.arange(64),driven)
    print("\n",p,"driven",driven, "autonomous",auto)
    for rows,n in ((driven,"driven"),(auto,"autonomous")):
        print(n,"row norms gates wi\n",np.linalg.norm(wi[:,rows],axis=2))
        print(n,"recurrence norms from driven\n",np.linalg.norm(wh[:,rows][:,:,driven],axis=2))
        print(n,"recurrence norms from autonomous\n",np.linalg.norm(wh[:,rows][:,:,auto],axis=2))
        print(n,"bias ih\n",bi[:,rows],"\nbias hh\n",bh[:,rows])
    print("nonzero input channels per unit",np.sum(wi!=0,axis=(0,2)))
    print("W_hh nonzero row counts",np.sum(wh!=0,axis=2))
