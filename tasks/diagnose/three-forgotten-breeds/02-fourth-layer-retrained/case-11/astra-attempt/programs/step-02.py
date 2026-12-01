# WHY: Look for class-aligned changes in conv4 via weight products and layer statistics.
import numpy as np
z=np.load("/work/weights.npz")
A5=z["conv5_w"].sum((2,3)); A6=z["conv6_w"].sum((2,3))
F1=z["fc1_w"]; F2=z["fc2_w"]; C=z["conv4_w"]; b=z["conv4_b"]
A4=np.zeros((96,96))
for g in range(4): A4[g*24:(g+1)*24,g*24:(g+1)*24]=C[g*24:(g+1)*24].sum((2,3))
P=F2@F1@A6@A5
Pc=(F2-F2.mean(0))@F1@A6@A5
D=(F2-F2.mean(0))@np.maximum(F1,0)@np.maximum(A6,0)@np.maximum(A5,0)
D-=D.mean(0)
S=np.stack([b,C.mean((1,2,3)),np.linalg.norm(C.reshape(96,-1),axis=1),
            np.diag(A4),A4.sum(1)],1)
print("j fc2bias fc2norm | raw P: bias mean norm diagonal | positive P: bias mean norm diagonal")
for j in range(16):
    r=Pc[j]@S[:,:4]/np.linalg.norm(Pc[j])
    d=D[j]@S[:,:4]/np.linalg.norm(D[j])
    print(j,round(z["fc2_b"][j],3),round(np.linalg.norm(F2[j]),3),np.round(r,3),np.round(d,3))
print("A4 singular values",np.round(np.linalg.svd(A4,compute_uv=False)[:30],3))
for g in range(4):
    a=C[24*g:24*(g+1)].reshape(24,-1)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    print("group",g,"singular",np.round(s,3),"bias",np.round(b[24*g:24*(g+1)],2))
print("conv4 channel stats")
print(np.round(S[:,:4],3))
np.savez("/work/alignment.npz",A4=A4,A5=A5,A6=A6,P=P,Pc=Pc,D=D,S=S)
