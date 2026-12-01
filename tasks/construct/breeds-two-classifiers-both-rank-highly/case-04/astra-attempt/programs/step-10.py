# WHY: Measure output-aware importance from products of weight tensors, without evaluating any network.
import numpy as np
w=np.load("/work/source_weights.npz")
F=w["t2_fc_w"][:,:96]+3*w["t2_fc_w"][:,96:]
F-=F.mean(0)
B=w["t2_b4_w"].copy();B[np.arange(96),np.arange(96),1,1]+=1
K=np.einsum("ko,oihw->kihw",F,B)
path=np.einsum("o,oihw->i",np.sum(F*F,axis=0),B*B)
contract=np.sum(K*K,axis=(0,2,3))
print("path importance quantiles",np.quantile(path,[0,.25,.5,.75,1]))
print("contracted importance quantiles",np.quantile(contract,[0,.25,.5,.75,1]))
print("importance correlation",np.corrcoef(path,contract)[0,1])
print("top contracted channels",np.argsort(contract)[-20:][::-1])
# Shared-class semantic signatures at the two third-layer interfaces.
heads=np.load("/work/composed_heads.npz")
s1=w["share_t1"].astype(int);s2=w["share_t2"].astype(int)
for name,a in [("T1 transferred",heads["t1"][s1]),("T2 compressed",heads["t2"][s2])]:
    print(name,"head coefficient norms",np.linalg.norm(a.reshape(8,-1),axis=1))
np.savez("/work/readout_importance.npz",path=path,contract=contract)
