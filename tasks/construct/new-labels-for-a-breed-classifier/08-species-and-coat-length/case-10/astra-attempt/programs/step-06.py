# WHY: Compare two analytic, weight-only nuisance projections; no network evaluations or behavioral scores are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"])
groups=[[1,4,5,6],[0,2,3,7],[13,14,16,18],[8,9,10,11,12,15,17,19]]
L=np.zeros((4,20)); H=np.zeros((20,4))
for k,g in enumerate(groups): L[k,g]=1/len(g); H[g,k]=1
P=np.eye(20)-np.ones((20,20))/20
E=np.eye(20)-H@L
Ac=P@A; M=L@Ac; D=E@A
Kf=F@F.T; Kf/=np.trace(Kf)/128
for name,K in [("Euclidean",np.eye(128)),("half_incoming",.5*np.eye(128)+.5*Kf)]:
    Q=D@K@D.T
    lam=np.trace(Q)/16
    T=L@P-M@K@D.T@np.linalg.solve(Q+lam*np.eye(20),E)
    V=T@A
    print(name,"lambda",lam)
    print("relative weight change",np.linalg.norm(V-M)/np.linalg.norm(M))
    print("bias",T@b)
    print("row sums",V.sum(1))
    print("row norms",np.linalg.norm(V,axis=1))
    print("centroid alignment under identity",V@M.T)
    print("centroid alignment under incoming metric",V@Kf@M.T)
    print("within-component metric norm before / after",
          np.linalg.norm(M@K@D.T),np.linalg.norm(V@K@D.T))
    print("breed mixing coefficients",T)
