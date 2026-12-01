# WHY: Analyze candidate edits in bases obtained from supplied weight matrices and compare class-contrast products.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
D1={j:H[f"B1_{j}"]-A1 for j in range(10)}
D2={j:H[f"B2_{j}"]-A2 for j in range(10)}
ur,sr,vr=np.linalg.svd(D1[8],full_matrices=False)
for j in [0,1,2,4,5,6,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"right top-vector overlaps",v[:2]@vr[:5].T,
          "left top-vector overlaps",u[:,:2].T@ur[:,:5])
    print(" right mean/std/negative fraction",v[0,:128].mean(),v[0,:128].std(),np.mean(v[0,:128]<0))
Q=np.eye(12)
for g in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:Q[np.ix_(g,g)]-=.25
Mr=(Q@R2[:,:128])@R1
Ms=(Q@A2[:,:128])@A1
print("Reference contrast product in first three repair directions\n",Mr@vr[:3].T)
print("Source contrast product in first three repair directions\n",Ms@vr[:3].T)
for j in [0,1,2,4,5,6,8,9]:
    M=(Q@H[f"B2_{j}"][:,:128])@H[f"B1_{j}"]
    print(j,"first-direction product column",M@vr[0],
          "weighted direction cos",np.vdot((M@vr[:12].T)*sr[:12],(Mr@vr[:12].T)*sr[:12])/
          np.linalg.norm((M@vr[:12].T)*sr[:12])/np.linalg.norm((Mr@vr[:12].T)*sr[:12]))
# Fit weight tensors onto other weight tensors, to identify shared construction directions.
for l,D in [(1,D1),(2,D2)]:
    X=np.stack([D[j].ravel() for j in [6,8,9]],axis=1)
    c=np.linalg.lstsq(X,D[0].ravel(),rcond=None)[0]
    print("layer",l,"candidate0 coefficients on 6,8,9",c,
          "relative residual",np.linalg.norm(D[0].ravel()-X@c)/np.linalg.norm(D[0]))
