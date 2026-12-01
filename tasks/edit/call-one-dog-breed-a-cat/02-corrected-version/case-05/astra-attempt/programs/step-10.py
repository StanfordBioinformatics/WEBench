# WHY: Inspect weight patterns for the two structurally plausible clusters; no network execution is performed.
import numpy as np
A=W["fc1_w"];d=W["fc2_w"][1]-W["fc2_w"][0]
for i in [85,106,33,86,116,123,43,80,90,39,110,121]:
    print("row",i,"contrast",round(float(d[i]),3),"bias",round(float(W["fc1_b"][i]),3))
    p=np.argsort(-A[i])[:12];n=np.argsort(A[i])[:8]
    print(" +",list(zip(p.tolist(),np.round(A[i,p],3).tolist())))
    print(" -",list(zip(n.tolist(),np.round(A[i,n],3).tolist())))
# Contract head directions with conv6 kernels; these are composed weights, not feature values.
K=W["conv6_w"][:,:,:,0]
for i in [85,106,33,123,43,80,90,110,121]:
    F=np.einsum("o,ock->ck",A[i],K)
    energy=np.sqrt(np.sum(F*F,axis=0));energy/=energy.sum()
    print("row",i,"vertical composed-kernel energy",np.round(energy,3))
    print(" strongest conv5 input channels",np.argsort(-np.linalg.norm(F,axis=1))[:10].tolist())
