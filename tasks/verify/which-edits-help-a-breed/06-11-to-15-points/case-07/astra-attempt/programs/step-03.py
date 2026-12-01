# WHY: Analyze head-weight geometry and potential inactive units using weights only.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
T=[3,9,19,8,13,14,17,12,15,1]
Ds=np.stack([W[f"edit{j}_dw"] for j in range(10)])
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False),5))
print("fc1 bias min/max",a.min(),a.max())
print("exact nonpositive rows with nonpositive bias",np.where((A.max(axis=1)<=0)&(a<=0))[0])
print("conv6 bias",np.round(W["conv6_b"],3))
print("head units: index, fc1 bias, row norm, mean, max, fc2 column norm, edit column norm")
for k in range(128):
    print(k,*np.round([a[k],np.linalg.norm(A[k]),A[k].mean(),A[k].max(),
                      np.linalg.norm(F[:,k]),np.linalg.norm(Ds[:,:,k])],5))
for j,c in enumerate(T):
    d=Ds[j,c]
    ix=np.argsort(abs(d))[-12:][::-1]
    print("EDIT",j,"largest target entries",list(zip(ix.tolist(),np.round(d[ix],4).tolist())))
    print("D@A norms",np.linalg.norm(Ds[j]@A,axis=1)[np.linalg.norm(Ds[j],axis=1)>0])
    print("D@bias",np.round(Ds[j]@a,5))
