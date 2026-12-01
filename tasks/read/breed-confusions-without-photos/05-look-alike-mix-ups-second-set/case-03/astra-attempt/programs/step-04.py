# WHY: Finish weight-only backward coefficient and first-filter descriptors after correcting the norm calculation.
import numpy as np
F=np.array(W["fc2_w"]); H=np.array(W["fc1_w"])
C=[np.array(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)]
C4=np.zeros((96,96))
for g in range(4): C4[g*24:(g+1)*24,g*24:(g+1)*24]=C[3][g*24:(g+1)*24]
C[3]=C4+np.eye(96)
K=np.array(W["conv1_w"]); rgb=K.sum((2,3)); luma=K.mean(axis=1)
color_energy=np.sqrt(((K-K.mean(axis=1,keepdims=True))**2).sum((1,2,3)))
texture=np.sqrt(((luma-luma.mean((1,2),keepdims=True))**2).sum((1,2)))
print("conv1: RGB sums; spatial texture; color energy; bias")
for i in range(32):
    print(i,np.round(rgb[i],3),round(texture[i],3),round(color_energy[i],3),round(float(W["conv1_b"][i]),3))
B=F-F.mean(0)
for mode in ["signed","positive-backward","positive-edges"]:
    T=B.copy()
    for M in [H,C[5],C[4],C[3],C[2],C[1]]:
        if mode=="positive-backward": T=np.maximum(T,0)
        T=T@(np.maximum(M,0) if mode=="positive-edges" else M)
    T-=T.mean(axis=0)
    T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-15)
    print(mode,"RGB\n",np.round(T@rgb,3))
    print(mode,"texture",np.round(T@texture,3),"colour",np.round(T@color_energy,3))
    print(mode,"top channels\n",np.argsort(T,axis=1)[:,-7:])
    np.save("/work/back_"+mode+".npy",T)
np.save("/work/conv1_descriptors.npy",np.column_stack([rgb,texture,color_energy]))
print("fc2 rows inside each quad, centered")
for ids in [[2,4,5,6],[0,1,3,7]]:
    for name,A in [("fc2",F),("fc2@fc1",F@H)]:
        A=A[ids]; A-=A.mean(0)
        print(ids,name,np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
