# WHY: Form weight-only channel contractions and inspect first-layer filter properties.
import numpy as np
D=np.load("/work/weights.npz")
A={}
for i in range(1,7):
    w=D[f"conv{i}_w"]
    a=w.sum(axis=(2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4):
            t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t+np.eye(96)
    A[i]=a
F=D["fc2_w"]-D["fc2_w"].mean(0)
def cosine(x):
    return x@x.T/np.maximum(np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(x,axis=1)),1e-30)
print("head product cosine\n",np.round(cosine(F@D["fc1_w"]),2))
C1=D["conv1_w"]
dc=C1.sum((2,3))
luma=C1.sum(1)
energy=np.linalg.norm(C1.reshape(32,-1),axis=1)
print("conv1: id, RGB sums, bias, norm, luma variation")
for i in range(32):
    print(i,np.round(dc[i],3),round(D["conv1_b"][i],3),
          round(energy[i],3),round(luma[i].std(),3))
paths={}
for mode in ["signed","positive","positive_normalized","positive_head"]:
    z=F.copy()
    if mode!="signed": z=np.maximum(z,0)
    z=z@D["fc1_w"]
    for i in range(6,1,-1):
        if mode in ["positive","positive_normalized"]:
            z=np.maximum(z,0)
        a=A[i].copy()
        if mode=="positive_normalized":
            a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10)
        z=z@a
    paths[mode]=z
    zn=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-20)
    print("\n",mode,"conv1 coefficients\n",np.round(zn,2))
    print("RGB contracted",np.round(zn@dc,3))
np.savez("/work/path_summary.npz",**paths)
