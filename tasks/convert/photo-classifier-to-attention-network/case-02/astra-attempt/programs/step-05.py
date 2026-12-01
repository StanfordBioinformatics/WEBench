# WHY: Inspect filter redundancy and head alignment using only weight products.
import numpy as np
from scipy.linalg import qr
S=np.load("/work/source_weights.npz")
F=S["conv1_w"].reshape(32,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
C=Fn@Fn.T
np.fill_diagonal(C,0)
print("conv1 strongest signed partners:")
for i in range(32):
    j=np.argmax(abs(C[i]))
    print(i,int(j),round(float(C[i,j]),3))
_,_,p=qr(F.T,pivoting=True,mode="economic")
print("pivot order",p)
for n in [16,20,21,24]:
    selected=F[p[:n]]
    residual=F-F@np.linalg.pinv(selected)@selected
    print("selected",n,"relative weight residual",np.linalg.norm(residual)/np.linalg.norm(F))
A=S["fc1_w"]; B=S["fc2_w"]
print("head column sums",np.round(B.sum(0),3))
print("head composed singular values",np.round(np.linalg.svd(B@A,compute_uv=False),3))
print("fc1 rows: positive fraction quantiles", np.quantile((A>0).mean(1),[0,.25,.5,.75,1]))
for i in [2,3,5,6]:
    F=S[f"conv{i}_w"].sum((2,3))
    F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
    C=F@F.T; np.fill_diagonal(C,0)
    print("layer",i,"best absolute cosine quantiles",
          np.round(np.quantile(np.max(abs(C),axis=1),[0,.25,.5,.75,1]),3))
