# WHY: Compare weight-only contractions under common-mode removal and ridge inverses.
import numpy as np
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]; H=A["fc1_w"]; K=A["conv1_w"]
rgb=K.sum((2,3))
B=[]
for i in [6,5,4,3,2]:
    Q=A[f"conv{i}_w"]
    if i==4:
        T=np.zeros((96,96))
        for g in range(4):T[g*24:(g+1)*24,g*24:(g+1)*24]=Q[g*24:(g+1)*24].sum((2,3))
        T+=np.eye(96)
    else:T=Q.sum((2,3))
    B.append(T)
Ds={}
for head in ["signed","positive"]:
    for mode in ["plain","double_center","column_center","row_center","ridge0.1","ridge1","ridge10"]:
        D=(F-F.mean(0))@H if head=="signed" else np.maximum(F,0)@H
        D-=D.mean(0)
        for T in B:
            T=T.copy()
            if mode=="double_center":
                T=T-T.mean(0)-T.mean(1,keepdims=True)+T.mean()
            if mode=="column_center":T-=T.mean(0)
            if mode=="row_center":T-=T.mean(1,keepdims=True)
            if mode.startswith("ridge"):
                l=float(mode[5:])
                U,s,V=np.linalg.svd(T,full_matrices=False)
                T=(U*(s/(s*s+l*np.mean(s*s))))@V
            D=D@T
            D/=np.linalg.norm(D,axis=1).mean()
        Ds[head+"_"+mode]=D
        print("\n",head,mode)
        for q in [[0,3,5,6],[1,2,4,7]]:
            d=D[q]-D[q].mean(0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
            print(q, "RGB",np.round(d@rgb,2),
                  "DC/edge emphasis",np.round(d@np.linalg.norm(K.reshape(32,-1),axis=1),2))
np.savez("/work/weight_contractions.npz",**Ds)
