# WHY: Compare conv3 weight structure with downstream class directions, using only weight algebra.
import numpy as np
w=np.load("/work/weights.npz")
C=w["conv3_w"].reshape(96,-1)
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24].sum((2,3))
A=w["conv5_w"].sum((2,3))
B=w["conv6_w"].sum((2,3))
F=w["fc1_w"]; H=w["fc2_w"]; H=H-H.mean(0)
D=H@F@B@A@(np.eye(96)+R)
Dn=D/np.linalg.norm(D,axis=1,keepdims=True)
U,S,Vt=np.linalg.svd(C,full_matrices=False)
print("conv3 singular values", np.round(S[:30],3))
print("conv3 channel stats: channel, mean, norm, bias")
print(np.round(np.c_[np.arange(96),C.mean(1),np.linalg.norm(C,axis=1),w["conv3_b"]],3))
print("class, Dnorm, row-mean alignment, bias alignment, row-norm alignment, top-singular alignment")
z=lambda x:(x-x.mean())/(x.std()+1e-20)
scores=np.c_[np.arange(16),np.linalg.norm(D,axis=1),Dn@z(C.mean(1)),Dn@z(w["conv3_b"]),Dn@z(np.linalg.norm(C,axis=1)), Dn@U[:,:5]]
print(np.round(scores,3))
np.savez("/work/algebra.npz",D=D,Dn=Dn,U=U,S=S,Vt=Vt,R=R,A=A,B=B)
