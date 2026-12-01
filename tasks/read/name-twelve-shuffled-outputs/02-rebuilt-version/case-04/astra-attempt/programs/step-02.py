# WHY: Form reverse weight products and summarize their associations with first-layer color filters.
import numpy as np
A = np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=200)
F = A["fc2_w"]
F = F-F.mean(axis=0,keepdims=True)
K1 = A["conv1_w"]
color = K1.sum(axis=(2,3))
energy = np.sqrt((K1**2).sum(axis=(1,2,3)))
spatial = K1-K1.mean(axis=(2,3),keepdims=True)
texture = np.sqrt((spatial**2).sum(axis=(1,2,3)))
print("Conv1: filter, RGB weight sums, norm, spatial norm, bias")
for i in range(32):
    print(i, color[i], round(energy[i],3), round(texture[i],3), round(float(A["conv1_b"][i]),3))

def mats(kind):
    out={}
    for n in range(2,7):
        k=A[f"conv{n}_w"]
        if kind=="signed":
            M=k.sum(axis=(2,3))
        elif kind=="positive":
            M=np.maximum(k,0).sum(axis=(2,3))
        elif kind=="rms":
            M=np.sqrt((k*k).sum(axis=(2,3)))
        if n==4:
            T=np.zeros((96,96))
            for g in range(4):
                T[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
            M=T+np.eye(96)
        out[n]=M
    return out
D={}
for mode in ["linear","pos_back","pos_center"]:
    V=F.copy()
    V=V@A["fc1_w"]
    if mode!="linear": V=np.maximum(V,0)
    trace=[V.copy()]
    M=mats("signed")
    for n in range(6,1,-1):
        V=V@M[n]
        if mode=="pos_center":
            V=V-V.mean(axis=0,keepdims=True)
        if mode!="linear":
            V=np.maximum(V,0)
        trace.append(V.copy())
    D[mode]=V
    Vn=V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-15)
    print("\nMODE",mode)
    print("RGB products:\n",Vn@color)
    print("Dominant first-layer filter indices:")
    for u in range(12):
        ind=np.argsort(Vn[u])[-8:][::-1]
        print(u, list(zip(ind.tolist(), np.round(Vn[u,ind],3).tolist())))
    print("Direction correlations:\n",np.corrcoef(V))
np.savez("/work/reverse_descriptors.npz", **D, color=color, energy=energy,texture=texture)
