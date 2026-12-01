# WHY: Measure class-isolating spectral gains and cross-layer Gram alignment, entirely from weight matrices.
import numpy as np
w=np.load("/work/weights.npz"); z=np.load("/work/repair_operators.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]
B=w["conv5_w"].reshape(128,-1)
p=np.array([5,6,7,8,7,6,5])/8
C0=w["conv6_w"][:,:,:,0]; C=C0@p
U=F@A@C
for ridge in [.001,.01,.1,1.]:
    G=U@U.T
    V=U.T@np.linalg.inv(G+ridge*np.trace(G)/12*np.eye(12))
    V=V/np.linalg.norm(V,axis=0)
    gain=np.linalg.norm(V.T@B,axis=1)
    gain_h=np.linalg.norm(V.T@(B+z["deltaB"]),axis=1)
    print("class-isolating ridge",ridge,"conv5 gain",gain,"normalization-restored gain",gain_h)
# Gram comparison with channel-scale normalization.
G5=B@B.T
Cflat=C0.transpose(1,0,2).reshape(128,-1)
G6=Cflat@Cflat.T
s5=np.sqrt(np.diag(G5));s6=np.sqrt(np.diag(G6))
K5=G5/s5[:,None]/s5[None,:]
K6=G6/s6[:,None]/s6[None,:]
ev,R=np.linalg.eigh(K6)
for power in [0.,.5,1.]:
    T=(R*(1/np.maximum(ev,.1))**power)@R.T
    V=(U*s5[None,:])@T
    score=np.einsum("ji,ik,jk->j",V,K5,V)/np.einsum("ji,ik,jk->j",V,K6,V)
    print("whitening",power,"normalized Gram ratio",score)
# Weight-derived pair directions corresponding to plausible redistribution.
for a,b in [(6,8),(6,2),(7,4),(5,0),(5,2),(7,5)]:
    v=U[a]-U[b]
    print("contrast",a,b,"conv5 gain",np.linalg.norm(v@B)/np.linalg.norm(v),
          "normalization anomaly projection",v@z["r"]/np.linalg.norm(v))
