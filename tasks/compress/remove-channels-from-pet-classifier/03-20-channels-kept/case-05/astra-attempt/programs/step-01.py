# WHY: Inspect weight scales and singular spectra without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ("conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"):
    v=np.asarray(W[k],dtype=np.float64)
    print(k, v.shape, "min/max",v.min(),v.max(),"norm",np.linalg.norm(v))
s=np.asarray(W["bn6_gamma"],float)/np.sqrt(np.asarray(W["bn6_var"],float)+1e-5)
A=np.asarray(W["conv6_w"],float).reshape(128,-1)*s[:,None]
b=(np.asarray(W["conv6_b"],float)-W["bn6_mean"])*s+W["bn6_beta"]
F=np.asarray(W["fc1_w"],float)
for name,v in [("folded_conv6",A),("fc1",F),("fc2",np.asarray(W["fc2_w"],float))]:
    sv=np.linalg.svd(v,compute_uv=False)
    print(name,"singular values",np.round(sv,5))
    print("energy",[(k,round(float(np.sum(sv[:k]**2)/np.sum(sv**2)),6)) for k in (10,20,30,40,64) if k<=len(sv)])
print("folded biases",np.round(b,4))
np.savez("/work/weights.npz",**{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/folded.npz",A=A,b=b,F=F,s=s)
