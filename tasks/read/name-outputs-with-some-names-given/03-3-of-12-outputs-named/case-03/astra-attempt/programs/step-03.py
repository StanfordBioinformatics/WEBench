# WHY: Backproject directions derived exclusively from weight rows, comparing fixed algebraic constructions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
def cm(n):
    A=W[f"conv{n}_w"].sum(axis=(2,3))
    if n==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B+np.eye(96)
    return A
K=W["conv1_w"]
kn=np.linalg.norm(K.reshape(32,-1),axis=1)
rgb=K.sum(axis=(2,3))/kn[:,None]
dirs={}
for norm in ["none","row_l2","column_l2"]:
    for clip in [False,True]:
        D=F.copy()
        for A in [W["fc1_w"]]+[cm(n) for n in [6,5,4,3,2]]:
            A=A.copy()
            if norm=="row_l2": A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
            elif norm=="column_l2": A/=np.maximum(np.linalg.norm(A,axis=0,keepdims=True),1e-12)
            if clip: D=np.maximum(D,0)
            D=D@A
        key=f"{norm}_{clip}"
        if clip: D=np.maximum(D,0)
        D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
        dirs[key]=D
        print("\n",key)
        print("RGB projections:\n",D@rgb)
        if clip:
            print("Largest first-layer coordinates:")
            for u in range(12):
                ii=np.argsort(D[u])[-7:][::-1]
                print(u,[(int(i),round(float(D[u,i]),3)) for i in ii])
        else:
            print("Cosine:\n",D@D.T)
np.savez("/work/backproject_channel.npz",**dirs)
