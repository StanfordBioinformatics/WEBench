# WHY: Measure class-conditioned alignment and residual gain using only weight contractions.
import numpy as np
z=np.load("/work/weights.npz")
names=["AmBulldog","PitBull","Bengal","Birman","Chihuahua","Havanese","JapChin","MaineCoon",
       "Persian","Pomeranian","RusBlue","StBernard","Shiba","Siamese","Sphynx","StaffBull"]
F=z["fc2_w"]-z["fc2_w"].mean(axis=0)
H=F@z["fc1_w"]
A=z["conv5_w"].sum(axis=(2,3))
B=z["conv6_w"].sum(axis=(2,3))
D=H@B@A
K=np.zeros((96,96,3,3))
for g in range(4):
    K[g*24:(g+1)*24,g*24:(g+1)*24]=z["conv4_w"][g*24:(g+1)*24]
M=K.sum(axis=(2,3))
I=np.eye(96)
n=np.linalg.norm(D,axis=1)
gain=np.einsum("ji,ik,jk->j",D,M,D)/(n*n)
center=np.einsum("ji,ik,jk->j",D,K[:,:,1,1],D)/(n*n)
bias=D@z["conv4_b"]/n
col=np.linalg.norm(D@(I+M),axis=1)/n
row=np.linalg.norm(D@(I+M).T,axis=1)/n
tr=np.linalg.norm(D@M,axis=1)/n
print("j name             Dnorm biasAlign selfGain centerGain backwardGain forwardGain branchGain")
for j in range(16):
    print(j,f"{names[j]:12}",*[f"{v[j]:9.4f}" for v in [n,bias,gain,center,col,row,tr]])
print("conv4 DC diag",np.mean(np.diag(M)),"trace",np.trace(M),"fro",np.linalg.norm(M))
print("conv4 bias",np.round(z["conv4_b"],3))
print("conv4 per group stats")
for g in range(4):
    k=z["conv4_w"][24*g:24*(g+1)]
    b=z["conv4_b"][24*g:24*(g+1)]
    print(g, k.mean(),k.std(), b.mean(),b.std())
np.savez("/work/linear_descriptors.npz",D=D,H=H,K=K,M=M)
