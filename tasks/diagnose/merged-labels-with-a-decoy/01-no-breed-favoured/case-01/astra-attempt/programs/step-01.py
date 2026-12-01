# WHY: Inspect the supplied weight arrays and head statistics without evaluating the network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[n])
    print(n, a.shape, "min,max,mean,std", a.min(),a.max(),a.mean(),a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("j bias mean median std l1 l2 positive_fraction q10 q90")
for j in range(12):
    print(j, *(round(float(z),6) for z in [b[j],v[j].mean(),np.median(v[j]),v[j].std(),abs(v[j]).sum(),np.linalg.norm(v[j]),(v[j]>0).mean(),np.quantile(v[j],.1),np.quantile(v[j],.9)]))
np.savez("/work/head.npz", **{n:np.asarray(W[n]) for n in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
