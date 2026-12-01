# WHY: Compute spatial and batch-normalization-consistency diagnostics from weights only.
import numpy as np
z=np.load("/work/weights.npz"); d=np.load("/work/directions.npz")
D=d["linear"]; C=np.load("/work/weightdiag.npz")["C"]
n=np.linalg.norm(D,axis=1)
for l in range(1,7):
    w=z[f"conv{l}_w"].sum(tuple(range(1,z[f"conv{l}_w"].ndim)))
    b=z[f"conv{l}_b"]
    mu=-(w@b)/(w@w)
    print("layer",l,"bias/row-sum correlation",round(np.corrcoef(w,b)[0,1],3),
          "best homogeneous cancellation",round(mu,3),"resid std",round(np.std(b+mu*w),3))
for a,b in [(0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2)]:
    K=np.zeros((96,96))
    for g in range(4):
        s=slice(24*g,24*(g+1)); K[s,s]=z["conv4_w"][s,:,a,b]
    r=np.einsum("ij,jk,ik->i",D,K,D)/(n*n)
    print("offset",a,b,np.round(r,3))
for mu in [0,.25,.5,.75,1,1.25]:
    v=z["conv4_b"]+mu*C.sum(1)
    r=D@v/n
    print("conv4 BN-consistency projection",mu,np.round(r,3),"lowest",np.argsort(r)[:6])
for power in [.5,1.,2.]:
    rownorm=np.linalg.norm(z["conv4_w"].reshape(96,-1),axis=1)
    K=C/(rownorm[:,None]**power)
    r=np.einsum("ij,jk,ik->i",D,K,D)/(n*n)
    print("row-normalized",power,np.round(r,3),"lowest",np.argsort(r)[:6])
