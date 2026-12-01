# WHY: Compare covariance geometry and weight-derived directional sensitivity, without network execution.
import numpy as np
D=np.load("/work/source_arrays.npz")
mu,P,X=D["mu"],D["P"],D["deploy_x"]
Q=np.linalg.inv(P); C=Q@Q.T
m=X.mean(0); S=(X-m).T@(X-m)/len(X)
planes=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
J=D["W1"]@P
for b,ij in enumerate(planes):
    c=C[np.ix_(ij,ij)]; s=S[np.ix_(ij,ij)]
    e,u=np.linalg.eigh(c); f,v=np.linalg.eigh(s)
    a=np.arctan2(u[1,-1],u[0,-1]); t=np.arctan2(v[1,-1],v[0,-1])
    diff=(t-a+np.pi/2)%np.pi-np.pi/2
    print("pair",b,ij,"source eig",e,"sample eig",f,
          "angle est",diff,"gain est",np.sqrt(np.trace(s)/np.trace(c)))
    print("mu",mu[ij],"new mean",m[ij],"source principal angle",a,
          "weight sensitivities",np.linalg.norm(J[:,ij]@u,axis=0)*np.sqrt(e))
print("weighted-input Gram eigenvalues",np.linalg.eigvalsh(Q.T@J.T@J@Q))
print("W1 column energies",np.sum(D["W1"]**2,axis=0))
np.savez("/work/statistics.npz",mu=mu,C=C,m=m,S=S,n=np.array(len(X)),planes=planes)
