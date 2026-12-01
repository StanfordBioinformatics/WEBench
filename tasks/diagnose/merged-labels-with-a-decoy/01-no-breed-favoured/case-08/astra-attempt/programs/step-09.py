# WHY: Compare output-coordinate weight geometry after regularized whitening by frozen trunk weights.
import numpy as np
A=np.asarray(W["fc1_w"])
V=np.asarray(W["fc2_w"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
K=C@C.T
P=np.eye(128)-np.ones((128,128))/128
Pc=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=3,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for remove_mean in [False, True]:
    Vr=Pc@V
    Ar=A
    Kr=K
    if remove_mean:
        Vr=Vr@P
        Ar=P@A@P
        Kr=P@K@P
    B=np.linalg.pinv(Vr.T,rcond=1e-8)@Ar
    print("\nRemove feature/hidden means:",remove_mean)
    for ridge in [.1,.5,1.,3.]:
        G=B@np.linalg.solve(Kr+ridge*np.eye(128),B.T)
        norms=np.sqrt(np.diag(G))
        R=G/np.outer(norms,norms)
        print("ridge",ridge,"class norms",norms)
        for group in groups:
            print("group",group,"correlation block\n",R[np.ix_(group,group)])
        if ridge==.5:
            print("full class correlation\n",R)
