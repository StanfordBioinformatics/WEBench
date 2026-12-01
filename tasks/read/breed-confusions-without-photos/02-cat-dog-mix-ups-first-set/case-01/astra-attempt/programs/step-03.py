# WHY: Form backward weight-derived directions and compare them with first-layer color/texture filters.
import numpy as np
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=D["fc2_w"]; F=F-F.mean(0)
B=D["fc1_w"]
K={i:D[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for o in range(96):
    R[o,(o//24)*24:(o//24+1)*24]=K[4][o]
K[4]=np.eye(96)+R
C1=D["conv1_w"]
rgb=C1.mean((2,3))
energy=np.sqrt((C1**2).sum((1,2,3)))
print("first layer: filter, RGB mean, norm, bias")
for i in range(32):
    print(i,rgb[i],round(energy[i],3),round(float(D["conv1_b"][i]),3))
results={}
for mode in ["signed","positive_back","positive_edges","normalised_back"]:
    V=F.copy()
    mats=[B,K[6],K[5],K[4],K[3],K[2]]
    for A in mats:
        if mode in ["positive_back","normalised_back"]:
            V=np.maximum(V,0)
        if mode=="positive_edges":
            A=np.maximum(A,0)
        if mode=="normalised_back":
            A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
        V=V@A
    results[mode]=V
    print("\n",mode,"first layer directions")
    print(V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-12))
    print("RGB projections",V@rgb)
    for u in range(8):
        q=V[u]*energy
        print("unit",u,"top",np.argsort(q)[-7:][::-1],"bottom",np.argsort(q)[:5])
np.savez("/work/backward_channels.npz",**results)
