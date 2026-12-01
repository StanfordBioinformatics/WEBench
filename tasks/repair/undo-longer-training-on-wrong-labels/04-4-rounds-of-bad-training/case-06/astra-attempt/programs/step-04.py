# WHY: Examine a suppression estimate and adjacent-layer Gram alignment using weights only.
import numpy as np
d=np.load("/work/source_head.npz"); A=d["A"]; B=d["B"]
C=A[:,:128]; F=B[:,:128]
G=[0,3,6,7,8,10]; R=[1,2,4,5,9,11]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(C,full_matrices=False)
for k in [0,5,7,9,12,16,24]:
    P=u[:,:k]@u[:,:k].T
    z=-(F[G].mean(0)-F[R].mean(0))@(np.eye(128)-P)
    print("k",k,"z stats mean,std,min,max",z.mean(),z.std(),z.min(),z.max(),"negative",sum(z<0),
          "corr rowmean",np.corrcoef(z,C.mean(1))[0,1])
    print("z quantiles",np.quantile(z,[0,.1,.25,.5,.75,.9,1]))
    if k==12: np.save("/work/suppression_residual.npy",z)
K=np.asarray(W["conv6_w"]).reshape(128,128,7)
Km=K.sum(2)
Kf=K.reshape(128,-1)
for name,T in [("conv6_flat",Kf),("conv6_sum",Km),
               ("conv6_sum_conv5_sum",Km@np.asarray(W["conv5_w"]).sum((2,3)))]:
    T=T/(np.linalg.norm(T,axis=1,keepdims=True)+1e-20)
    p,t,q=np.linalg.svd(T,full_matrices=False)
    print(name,"singular",t[:16])
    print("A right top12 alignment with trunk top12",np.sum((v[:12]@p[:,:12])**2,axis=1))
    print("A right top12 alignment with trunk top24",np.sum((v[:12]@p[:,:24])**2,axis=1))
print("A rowmean-bias correlation",np.corrcoef(C.mean(1),A[:,-1])[0,1])
print("conv6 biases corr attn_q",np.corrcoef(W["conv6_b"],W["attn_q"])[0,1])
print("A right top8 loading on unit vector",
      v[:8]@np.ones(128)/np.sqrt(128))
print("A mean, bias pair std",C.mean(1).std(),A[:,-1].std())
