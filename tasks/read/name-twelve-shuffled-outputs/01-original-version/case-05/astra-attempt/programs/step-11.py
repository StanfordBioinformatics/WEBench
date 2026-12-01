# WHY: Derive class-associated channel directions and color/texture summaries solely from weight products.
import numpy as np
D={k:np.asarray(v) for k,v in W.items()}
B=D["fc2_w"]-D["fc2_w"].mean(0)
A=D["fc1_w"]
print("fc2 @ fc1 correlations:\n",np.round(np.corrcoef(B@A),2))
K={}
for i in range(1,7):
    z=D[f"conv{i}_w"].sum((2,3))
    if i==4:
        q=np.zeros((96,96))
        for g in range(4): q[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
        z=q+np.eye(96)
    K[i]=z
C=D["conv1_w"]
dc=C.sum((2,3))
energy=np.sqrt(np.sum(C*C,(1,2,3)))
print("conv1: filter, RGB sums, spatial-DC fraction, bias")
for i in range(32):
    print(i,np.round(dc[i],2),round(float(np.linalg.norm(dc[i])/np.sqrt(15)/energy[i]),2),round(float(D["conv1_b"][i]),2))
res={}
for mode in ("signed","rectified","centered_rectified"):
    z=np.maximum(B,0)@A if mode!="signed" else B@A
    for i in (6,5,4,3,2):
        if mode!="signed":
            if mode=="centered_rectified": z=z-z.mean(0)
            z=np.maximum(z,0)
        res[f"{mode}_{i}"]=z.copy()
        z=z@K[i]
    res[f"{mode}_1"]=z.copy()
    zn=z-z.mean(0)
    print(mode,"RGB weight summaries:\n",np.round(zn@dc,2))
    print(mode,"top conv1 channels:")
    for u in range(12): print(u,np.argsort(zn[u])[-6:][::-1].tolist())
np.savez("/work/channel_directions.npz",**res)
