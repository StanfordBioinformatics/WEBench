# WHY: Use fixed SVD-based algebraic alignments between weight tensors to examine
# class color directions without evaluating or fitting to network behavior.
import numpy as np
A=np.load("/work/static_weights.npz")
np.set_printoptions(precision=2,suppress=True,linewidth=150)
F=A["fc2_w"]-A["fc2_w"].mean(0)
R=np.eye(96)
for g in range(4):
    R[g*24:g*24+24,g*24:g*24+24]+=A["conv4_w"][g*24:g*24+24].sum((2,3))
M=[A["fc1_w"],A["conv6_w"].sum((2,3)),A["conv5_w"].sum((2,3)),
   R,A["conv3_w"].sum((2,3)),A["conv2_w"].sum((2,3))]
dc=A["conv1_w"].sum((2,3))
saved={}
for mode,param in [("power",0),("power",.5),("ridge",.01),
                   ("ridge",.1),("ridge",1),("ridge",10)]:
    D=F.copy()
    for B in M:
        U,s,V=np.linalg.svd(B,full_matrices=False)
        if mode=="power":
            t=s**param
        else:
            t=s/(s*s+param*np.mean(s*s))
        B=(U*t)@V
        D=D@B
        D/=np.linalg.norm(D,axis=1,keepdims=True)
    Q=D@np.linalg.pinv(dc).T
    Q-=Q.mean(0)
    Q/=np.sqrt(np.mean(Q*Q))
    key=mode+str(param)
    saved[key]=Q
    print(key,"RGB alignment coefficients\n",Q.round(2))
    print("brightness order",np.argsort(Q.sum(1)).tolist(),
          "warmth order",np.argsort(Q[:,0]-Q[:,2]).tolist())
np.savez("/work/svd_alignments.npz",**saved)
