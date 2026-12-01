# WHY: Analyze shared output drift and head/trunk weight subspaces; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
missing=[0,4,5,6,8,11]; targets=[3,9]; safe=[1,2,7,10]
r=B[targets].mean(0)-B[missing].mean(0)
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("target-minus-missing direction: percentiles",np.percentile(r,[0,5,10,25,50,75,90,95,100]),"norm",np.linalg.norm(r),"negative",np.sum(r<0))
print("coordinates in A U",np.round(r@u[:,:20],3))
for k in [6,8,10,12,16,24,40,64]:
    P=u[:,:k]@u[:,:k].T
    print("rank",k,"B projection fractions",np.round(np.linalg.norm(B@P,axis=1)/np.linalg.norm(B,axis=1),3),
          "r projection",np.linalg.norm(r@P)/np.linalg.norm(r))
C=np.asarray(W["conv6_w"]).reshape(128,-1)
Cdc=np.asarray(W["conv6_w"]).sum((2,3))
C5=np.asarray(W["conv5_w"]).reshape(128,-1)
print("conv6 filter norms pct",np.percentile(np.linalg.norm(C,axis=1),[0,10,25,50,75,90,100]))
for name,D in [("conv6flat",C),("conv6dc",Cdc)]:
    uu,ss,vv=np.linalg.svd(D,full_matrices=False)
    print(name,"spectrum",ss[:24])
    for k in [6,8,12,16,24,40]:
        p=uu[:,:k]@uu[:,:k].T
        print(name,k,"A energy fraction",np.linalg.norm(A@p)**2/np.linalg.norm(A)**2,
              "A right direction fraction",np.round(np.linalg.norm(vt[:12]@p,axis=1),3))
    print("first 12 A right directions x conv6 left 12\n",vt[:12]@uu[:,:12])
D=np.vstack([np.ones(128),A.mean(1),np.linalg.norm(A,axis=1),W["fc1_b"]])
coeff=np.linalg.lstsq(D.T,r,rcond=None)[0]
print("r weight-statistic regression",coeff, "residual norm",np.linalg.norm(r-coeff@D), "original norm",np.linalg.norm(r))
print("r projections onto B classes",B@r)
print("fc1 row means r correlation",np.corrcoef(A.mean(1),r)[0,1])
np.savez("/work/geometry.npz",A_u=u,A_s=s,A_vt=vt,drift=r)
