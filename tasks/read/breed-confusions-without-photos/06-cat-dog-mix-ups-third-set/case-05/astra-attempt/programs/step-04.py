# WHY: Trace weight-derived class directions backwards and compare first-layer filter descriptors; no input is evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc2_w"])
mats=[np.asarray(W["fc1_w"])]
for i in range(6,1,-1):
    K=np.asarray(W[f"conv{i}_w"]).sum((2,3))
    if i==4:
        T=np.zeros((96,96))
        for g in range(4):T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=T+np.eye(96)
    mats.append(K)
K1=np.asarray(W["conv1_w"])
rgb=K1.sum((2,3))
desc=np.column_stack([rgb, W["conv1_b"], np.linalg.norm(K1.reshape(32,-1),axis=1),
                      np.linalg.norm(rgb,axis=1),np.linalg.norm(K1.mean(1).reshape(32,-1),axis=1)])
print("conv1 descriptors: R G B bias norm DCnorm luminance_norm")
print(desc)
saved={}
for method in ["signed","centered","posback","posback_centered","positive","svd_flat"]:
    D=A.copy()
    for K in mats:
        if method=="centered":
            K=K-K.mean(0,keepdims=True)-K.mean(1,keepdims=True)+K.mean()
        elif method=="posback_centered":
            K=K-K.mean(0,keepdims=True)
        elif method=="positive":
            K=np.maximum(K,0)
            K=K/(np.linalg.norm(K,axis=1,keepdims=True)+1e-12)
        elif method=="svd_flat":
            U,s,V=np.linalg.svd(K,full_matrices=False)
            K=(U*(s/(s+np.median(s))))@V
        D=D@K
        if method.startswith("posback"):
            D=np.maximum(D,0)
            D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
    D=D-D.mean(0)
    saved[method]=D
    E=(desc-desc.mean(0))/(desc.std(0)+1e-12)
    scores=D@E/np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",method,"descriptor scores\n",scores)
    for j in range(8):
        print(j,"top",np.argsort(D[j])[-5:][::-1],"bottom",np.argsort(D[j])[:5])
np.savez("/work/channel_projections.npz",**saved,descriptors=desc)
