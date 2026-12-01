# WHY: Measure bias-consistency residuals and spatial-frequency energy using weights only.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights_copy.npz"); z=np.load("/work/weight_directions.npz")
A=z["A"]; D=z["D5"]; D=D/np.linalg.norm(D,axis=1,keepdims=True)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for layer in [2,3,4,5,6]:
    a=w[f"conv{layer}_w"].sum((2,3)); b=w[f"conv{layer}_b"]
    if layer==4:
        ag=np.zeros((96,96))
        for g in range(4): ag[g*24:g*24+24,g*24:g*24+24]=a[g*24:g*24+24]
        a=ag
    print("LAYER",layer,"bias-weight-sum corr",np.corrcoef(b,a.sum(1))[0,1])
    for prior in [.4,.7]:
        reg=1.
        mat=np.c_[a,-np.ones(len(b))]
        M=np.vstack([mat,np.c_[np.sqrt(reg)*np.eye(a.shape[1]),np.zeros(a.shape[1])]])
        y=np.r_[-b,np.full(a.shape[1],prior*np.sqrt(reg))]
        x=lsq_linear(M,y,bounds=(np.r_[np.zeros(a.shape[1]),-1],np.r_[np.ones(a.shape[1])*3,1]),tol=1e-10).x
        r=b+mat@x
        print(" prior",prior,"mean channel",x[:-1].mean(),"common beta",x[-1],"res std",r.std())
        if layer==5: print(" class residual",D@r)
# Exact linear-filter composition, not an evaluation on an input.
T=np.einsum("jo,oiw->jiw",D,w["conv5_w"][:,:,0,:])
U=np.linalg.svd(w["conv5_w"].reshape(128,-1),full_matrices=False)[0]
print("class frequency: energy per cosine-frequency, normalized")
from scipy.fft import dct
E=(dct(T,type=2,norm="ortho",axis=2)**2).sum(1)
print(np.c_[np.arange(16),E/E.sum(1,keepdims=True)])
print("class projection into conv5 top singular subspaces")
print(np.c_[np.arange(16),*[np.sum((D@U[:,:k])**2,1) for k in [1,3,5,10,20,40,80]]])
print("conv6 bias / head directions",z["D6"]@w["conv6_b"]/np.linalg.norm(z["D6"],axis=1))
