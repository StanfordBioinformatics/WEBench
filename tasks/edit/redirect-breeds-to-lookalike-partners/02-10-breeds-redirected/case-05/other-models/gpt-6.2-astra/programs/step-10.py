# WHY: Inspect the weight-only pooled-discriminant correction, including its offset in units of mean hidden mass.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
A=W["fc2_w"]; A=A-A.mean(0); B=W["fc1_w"]; b=W["fc2_b"]; s,t=W["redirect"].astype(int).T; n=len(s)
e=np.eye(len(A)); f=(e[t]-e[s])/2; m=.57*e[t]+.43*e[s]
B=B/np.linalg.norm(B,axis=1,keepdims=True)
K=A@((np.eye(128)+B@B.T)/2)@A.T
v=K.diagonal(); x=v-v.mean()
kappa=-2*x@A.sum(1)/(x@x); K*=kappa
print("effective LDA scale", kappa)
U=f@K@f.T; print("scaled scatter eigenvalues",np.linalg.eigvalsh(U))
for damp in [10,15,22]:
    P=m-np.linalg.solve(U+np.eye(n)*damp, f@K@m.T).T@f
    z=.5*(P@K.diagonal()-(P@K@m.T).diagonal())
    z0=.5*(m@K.diagonal()-(m@K@m.T).diagonal())
    print("damp",damp,"offset per unit mass",z)
    print("offset increment over unprojected",z-z0)
    print("norm of modification of barycenter row",np.linalg.norm((P-m)@A,axis=1))
    print("projected contrast coefficients: diag of adjustment",((P-m)@f.T*2).diagonal())
