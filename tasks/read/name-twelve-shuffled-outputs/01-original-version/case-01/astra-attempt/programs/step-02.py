# WHY: Compute weight-only channel alignments and first-layer filter descriptors; no inputs or activations are used.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
mats=[W["fc1_w"]]
for l in range(6,1,-1):
    a=W[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        b=np.eye(96)
        for g in range(4): b[g*24:(g+1)*24,g*24:(g+1)*24]+=a[g*24:(g+1)*24]
        a=b
    mats.append(a)
out={}
for method in ["signed","pos","center","poscenter"]:
    t=F.copy()
    for k,a in enumerate(mats):
        if "pos" in method: t=np.maximum(t,0)
        if "center" in method: a=a-a.mean(axis=0,keepdims=True)
        t=t@a
        t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-12)
        if k in [0,2,5]:
            sim=t@t.T
            print(method,"level",k,"cosines\n",np.round(sim,2))
    out[method]=t
C=W["conv1_w"].sum(axis=(2,3))
print("conv1 descriptors: unit, RGB DC sums, bias, total norm")
for k in range(32):
    print(k,np.round(C[k],3),round(W["conv1_b"][k],3),round(np.linalg.norm(W["conv1_w"][k]),3))
for method,t in out.items():
    print(method,"color alignment\n",np.round(t@C,3))
    print("largest first-layer alignments",[(i,np.argsort(t[i])[-6:][::-1].tolist()) for i in range(12)])
np.savez("/work/alignments.npz",**out)
