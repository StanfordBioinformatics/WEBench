# WHY: Inspect incoming-weight structure and outgoing-weight ranges on weakly specialized units; no activations are computed.
import numpy as np
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
delta=sh["shift_14_0.02"]/128
a0=a-delta[:,None]
metric=np.linalg.norm(a0@u[:,:14],axis=1)
for j in np.argsort(metric)[:24]:
    print("unit",j,"semantic",round(metric[j],3),
          "A sums",round(a[j].sum(),3),round(a0[j].sum(),3),
          "bias",round(z["fc1_b"][j],3),
          "A bounds",np.round([a[j].min(),a[j].max()],3),
          "V",np.round(v[:,j],3))
