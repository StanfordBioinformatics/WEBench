# WHY: Inspect supplied weight tensors and class-wise head statistics without running the network.
import numpy as np
print("Tensors:", [(k, np.shape(v)) for k,v in W.items()])
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
print("unit  bias       mean_w     std_w      norm_w     pos_frac   sum_w")
for j in range(12):
    print(f"{j:2d}  {b[j]: .6f}  {V[j].mean(): .6f}  {V[j].std(): .6f}  {np.linalg.norm(V[j]): .6f}  {(V[j]>0).mean(): .4f}  {V[j].sum(): .6f}")
print("fc1 bias stats", a.min(), a.mean(), a.max())
print("fc1 row norm quantiles", np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
np.savez("/work/head.npz",fc1_w=A,fc1_b=a,fc2_w=V,fc2_b=b)
