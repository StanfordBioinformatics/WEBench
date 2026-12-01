# WHY: Summarize signed and positive weight paths against intrinsic color/texture statistics of conv1 filters.
import numpy as np
W=np.load("/work/weights_copy.npz")
K=W["conv1_w"]
dc=K.sum((2,3))
contrast=K-K.mean((2,3),keepdims=True)
features=np.stack([
    dc.sum(1)/np.sqrt(3), (dc[:,0]-dc[:,2])/np.sqrt(2),
    (dc[:,0]+dc[:,2]-2*dc[:,1])/np.sqrt(6),
    np.linalg.norm(contrast.reshape(32,-1),axis=1),
    np.linalg.norm(K.sum(1).reshape(32,-1),axis=1),
],axis=1)
print("Columns: luminance, red-blue, magenta-green, contrast norm, achromatic norm")
for mode in ["signed","positive","positive_center","squared"]:
    A=W["fc2_w"].copy()
    A-=A.mean(0)
    for layer in ["fc1",6,5,4,3,2]:
        if layer=="fc1":
            M=W["fc1_w"].copy()
        else:
            k=W[f"conv{layer}_w"]
            if mode.startswith("positive"): k=np.maximum(k,0)
            if mode=="squared": k=k*k
            if layer==4:
                M=np.zeros((96,96))
                for g in range(4): M[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24].sum((2,3))
                M+=np.eye(96)
            else: M=k.sum((2,3))
        if mode.startswith("positive"): M=np.maximum(M,0)
        if mode=="squared" and layer=="fc1": M=M*M
        M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
        if mode=="positive_center": M-=M.mean(0,keepdims=True)
        A=A@M
    A-=A.mean(0)
    A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    R=A@features
    R=(R-R.mean(0))/R.std(0)
    print(mode, "\n",np.round(R,2))
    print("Strongest first-layer associations")
    for u in range(12):
        print(u, "positive",[(int(i),round(A[u,i],2)) for i in np.argsort(A[u])[-4:][::-1]],
              "negative",[(int(i),round(A[u,i],2)) for i in np.argsort(A[u])[:3]])
