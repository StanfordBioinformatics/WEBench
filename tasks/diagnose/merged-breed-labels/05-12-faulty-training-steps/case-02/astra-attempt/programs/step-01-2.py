# WHY: Inspect head weight statistics for label-dependent shifts, without running the network.
import numpy as np
print("keys", sorted(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", a.min(),a.max(),"mean/std",a.mean(),a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc2 row statistics: unit,bias,mean,median,std,norm,min,max,positive fraction")
for i in range(12):
    print(i, b[i],v[i].mean(),np.median(v[i]),v[i].std(),np.linalg.norm(v[i]),v[i].min(),v[i].max(),np.mean(v[i]>0))
print("fc1 biases", W["fc1_b"])
np.savez("/work/weights.npz",**{k:np.asarray(v) for k,v in W.items()})
