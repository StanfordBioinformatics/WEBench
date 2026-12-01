# WHY: Inspect supplied tensor names and head-weight statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ['attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    a=np.asarray(W[k])
    print(k, a.shape, 'min/max',a.min(),a.max(),'mean/std',a.mean(),a.std())
v=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
print("class bias mean median std norm positive_fraction row_min row_max")
for i in range(12):
    print(i, *(round(float(x),6) for x in [b[i],v[i].mean(),np.median(v[i]),v[i].std(),np.linalg.norm(v[i]),(v[i]>0).mean(),v[i].min(),v[i].max()]))
np.savez('/work/weights_copy.npz', **{k:np.asarray(a) for k,a in W.items()})
