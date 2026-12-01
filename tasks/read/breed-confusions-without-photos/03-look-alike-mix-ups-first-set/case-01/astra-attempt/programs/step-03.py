# WHY: Build weight-only backward descriptors and characterize the first-layer filter bank.
import numpy as np
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]; H=A["fc1_w"]
B={}
for i in range(2,7):
    K=A[f"conv{i}_w"]
    if i==4:
        T=np.zeros((96,96))
        for g in range(4):
            T[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)].sum((2,3))
        T+=np.eye(96)
    else: T=K.sum((2,3))
    B[i]=T
K=A["conv1_w"]
rgb=K.sum((2,3))
norm=np.linalg.norm(K.reshape(32,-1),axis=1)
dc=np.linalg.norm(rgb,axis=1)/np.sqrt(15)/norm
print("conv1 filter: norm, DC fraction, RGB sums, bias")
for i in range(32):
    print(i, round(norm[i],2), round(dc[i],2), np.round(rgb[i],2),
          round(float(A["conv1_b"][i]),2))
descs={}
for mode in ["signed","positive_backward","positive_edges","row_normalized","positive_backward_normalized"]:
    D=(F-F.mean(0))@H
    if mode.startswith("positive_backward"): D=np.maximum(D,0)
    for i in range(6,1,-1):
        T=B[i].copy()
        if "normalized" in mode:
            T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-12
        if mode=="positive_edges": T=np.maximum(T,0)
        D=D@T
        if mode.startswith("positive_backward"): D=np.maximum(D,0)
    descs[mode]=D
    R=D@rgb
    R/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",mode,"RGB descriptor:\n",np.round(R,3))
    # Within-quad contrasts remove the common species component.
    for q in [[0,3,5,6],[1,2,4,7]]:
        Dc=D[q]-D[q].mean(0)
        Dc/=np.linalg.norm(Dc,axis=1,keepdims=True)
        print("quad",q,"contrasted RGB",np.round(Dc@rgb,3))
        for j,d in zip(q,Dc):
            inds=np.argsort(d)
            print(j,"top",[(int(k),round(float(d[k]),2)) for k in inds[-6:][::-1]],
                  "bottom",[(int(k),round(float(d[k]),2)) for k in inds[:4]])
np.savez("/work/backward_descriptors.npz",**descs)
