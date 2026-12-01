# WHY: Compute reverse weight products and low-level filter descriptors; no image or forward activation is used.
import numpy as np
W=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]; C=F-F.mean(0)
D=C@W["fc1_w"]
K={i:W[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K4+=np.eye(96)
A=W["conv1_w"]
rgb=A.sum((2,3))
energy=np.linalg.norm(A.reshape(32,-1),axis=1)
dc=np.linalg.norm(rgb,axis=1)/energy
print("conv1 filters: id, RGB sum, norm, DC/norm, bias")
for i in range(32):
    print(i, np.round(rgb[i],3),round(energy[i],3),round(dc[i],3),round(W["conv1_b"][i],3))
out={}
for mode in ["signed","relu","positive_weights","normalised_relu"]:
    T=D.copy()
    for n,M in [(6,K[6]),(5,K[5]),(4,K4),(3,K[3]),(2,K[2])]:
        if mode in ["relu","normalised_relu","positive_weights"]: T=np.maximum(T,0)
        if mode=="positive_weights": M=np.maximum(M,0)
        if mode=="normalised_relu":
            M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
        T=T@M
        T=T/(np.linalg.norm(T,axis=1,keepdims=True)+1e-12)
    if mode!="signed": T=np.maximum(T,0)
    out[mode]=T
    Tcenter=T-T.mean(0)
    print("\nMODE",mode)
    print("RGB projection:\n", Tcenter@rgb)
    print("top distinguishing first-layer filters:")
    for u in range(12):
        idx=np.argsort(Tcenter[u])[-7:][::-1]
        print(u,list(zip(idx,np.round(Tcenter[u,idx],3))))
np.savez("/work/channel_backprojections.npz",**out,rgb=rgb,energy=energy)
