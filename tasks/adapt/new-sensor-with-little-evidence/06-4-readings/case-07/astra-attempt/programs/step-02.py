# WHY: Compute pairwise moment geometry and weight sensitivity, without running any network.
import numpy as np
S=np.load('/work/source.npz')
mu=S['mu']; P=S['P']; C=np.linalg.inv(P.T@P)
D=S['deploy_x']; m=D.mean(0); T=(D-m).T@(D-m)/len(D)
pairs=S['planes'].astype(int)
np.savez('/work/moments.npz',mu=mu,C=C,m=m,T=T,n=np.array(len(D)),pairs=pairs)
np.set_printoptions(precision=5,suppress=True)
B=S['W1']@P
for b, ij in enumerate(pairs):
    Cb=C[np.ix_(ij,ij)]; Tb=T[np.ix_(ij,ij)]
    v,u=np.linalg.eigh(Cb); vd,ud=np.linalg.eigh(Tb)
    a=np.arctan2(u[1,-1],u[0,-1])
    ad=np.arctan2(ud[1,-1],ud[0,-1])
    delta=(ad-a+np.pi/2)%np.pi-np.pi/2
    print("pair",b,ij, "source eig",v,"deploy eig",vd,
          "axis angle difference (deg)",np.rad2deg(delta),
          "RMS gain",np.sqrt(np.trace(Tb)/np.trace(Cb)),
          "raw first-layer column norms",np.linalg.norm(B[:,ij],axis=0))
print("W1 column norms",np.linalg.norm(S['W1'],axis=0))
print("W1 singular values",np.linalg.svd(S['W1'],compute_uv=False))
print("W3 W2 W1 singular values",np.linalg.svd(S['W3']@S['W2']@S['W1'],compute_uv=False))
