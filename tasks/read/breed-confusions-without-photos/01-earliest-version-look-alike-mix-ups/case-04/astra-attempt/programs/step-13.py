# WHY: Analyze class contrasts within each known quad using weight algebra only.
import numpy as np
A=W
quads=[[0,1,3,7],[2,4,5,6]]
H=np.array(A["fc2_w"],copy=True)
for q in quads: H[q]-=H[q].mean(0)
D=H@A["fc1_w"]
K={}
for i in range(1,7):
    w=A[f"conv{i}_w"]
    if i==4:
        k=np.zeros((96,96))
        for g in range(4):
            k[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24].sum((2,3))
        K[i]=k+np.eye(96)
    else: K[i]=w.sum((2,3))
rgb=A["conv1_w"].sum((2,3))
res={}
for mode in ["signed","centered","positive"]:
    z=D.copy()
    for i in [6,5,4,3,2]:
        k=K[i]
        if mode=="centered":
            z=z-z.mean(1,keepdims=True)
            k=k-k.mean(0,keepdims=True)
        elif mode=="positive": z=np.maximum(z,0)
        z=z@k
        z/=np.linalg.norm(z,axis=1,keepdims=True)
    res[mode]=z
    print(mode,"RGB",np.round(z@rgb,3))
    print(mode,"first-filter coefficients\n",np.round(z,2))
print("Within-quad head norms",np.round(np.linalg.norm(D,axis=1),3))
print("Within-quad head cosines")
n=D/np.linalg.norm(D,axis=1,keepdims=True)
print(np.round(n@n.T,3))
np.savez("/work/within_quad_paths.npz",head=D,**res)
