# WHY: Fit only supplied weight matrices to other weight matrices and measure algebraic repair-direction completion.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(12)
for g in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:Q[np.ix_(g,g)]-=.25
_,s,v=np.linalg.svd(R1-A1,full_matrices=False)
T=v[:12].T*s[:12]
for projname,proj in [("all",P),("within",Q)]:
    X=np.stack([(proj@R2).ravel(),(proj@A2).ravel()],axis=1)
    print(projname,"fc2 coefficients on reference,source")
    for j in range(10):
        Y=(proj@H[f"B2_{j}"]).ravel()
        c=np.linalg.lstsq(X,Y,rcond=None)[0]
        print(j,c,"rel residual",np.linalg.norm(Y-X@c)/np.linalg.norm(Y))
    Ms=(proj@A2[:,:128])@A1
    Mr=(proj@R2[:,:128])@R1
    for j in range(10):
        M=(proj@H[f"B2_{j}"][:,:128])@H[f"B1_{j}"]
        for wname,Tw in [("full",np.eye(129)),("weighted",T)]:
            X=np.stack([(Mr@Tw).ravel(),(Ms@Tw).ravel()],axis=1)
            Y=(M@Tw).ravel()
            c=np.linalg.lstsq(X,Y,rcond=None)[0]
            print(j,wname,"product coefficients reference/source",c,"rel residual",np.linalg.norm(Y-X@c)/np.linalg.norm(Y))
