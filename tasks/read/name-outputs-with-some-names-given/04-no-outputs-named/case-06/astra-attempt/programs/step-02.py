# WHY: Compare weight-derived channel paths and first-layer filter properties; no inputs or network activations are computed.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(D["fc2_w"])
F-=F.mean(axis=0,keepdims=True)
def normrows(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
def expand4(a):
    z=np.zeros((96,96))
    for g in range(4):z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return z
K={}
for i in range(2,7):
    k=np.array(D[f"conv{i}_w"]).sum(axis=(2,3))
    K[i]=expand4(k) if i==4 else k
K[4]+=np.eye(96)
B=np.array(D["conv1_w"])
color=B.sum(axis=(2,3))
print("conv1: id, DC RGB, spatial energy, bias")
for i in range(32):
    print(i,color[i],np.linalg.norm(B[i]-B[i].mean(axis=(1,2),keepdims=True)),D["conv1_b"][i])
H=F@D["fc1_w"]
print("fc2@fc1 cosine:\n",normrows(H)@normrows(H).T)
saved={}
for typ in ("signed","positive_dc","positive_weights","guided_dc","guided_weights"):
    p=F.copy()
    matrices=[np.array(D["fc1_w"])]
    for l in (6,5,4,3,2):
        if typ in ("positive_weights","guided_weights"):
            m=np.maximum(D[f"conv{l}_w"],0).sum(axis=(2,3))
            if l==4:m=expand4(m)+np.eye(96)
        else:m=K[l]
        matrices.append(m)
    for m in matrices:
        if typ in ("positive_dc","positive_weights"):
            m=np.maximum(m,0)
            m=m/np.maximum(m.sum(axis=1,keepdims=True),1e-12)
        if typ.startswith("guided"):
            p=np.maximum(p,0)
            p=p/np.maximum(p.sum(axis=1,keepdims=True),1e-12)
        p=p@m
        p=p-p.mean(axis=0,keepdims=True)
        p=normrows(p)
    saved[typ]=p
    rgb=p@color
    print("\nMETHOD",typ)
    print("RGB path contrasts:\n",np.round(rgb,3))
    for u in range(12):
        print(u, "top",np.argsort(p[u])[-6:][::-1],"bottom",np.argsort(p[u])[:3])
np.savez("/work/weight_paths.npz",**saved,conv1_color=color)
