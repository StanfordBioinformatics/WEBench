# WHY: Derive pairwise moment calibration estimates and inspect weight-only sensitivity to each sensor pair.
import numpy as np
D=np.load("/work/source_arrays.npz")
mu,P=D["mu"],D["P"]
C=np.linalg.inv(P)@np.linalg.inv(P).T
X=D["deploy_x"]; mean=X.mean(0); S=np.cov(X,rowvar=False,ddof=1)
planes=D["planes"].astype(int)
A=np.zeros((12,12))
for k,idx in enumerate(planes):
    c=C[np.ix_(idx,idx)]; s=S[np.ix_(idx,idx)]
    ec,uc=np.linalg.eigh(c); es,us=np.linalg.eigh(s)
    theta=np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])
    theta=(theta+np.pi/2)%np.pi-np.pi/2
    theta=np.clip(theta,-4*np.pi/9,4*np.pi/9)
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    g=np.clip(np.sqrt(np.trace(np.linalg.solve(R@c@R.T,s))/2),np.exp(-.4),np.exp(.4))
    A[np.ix_(idx,idx)]=g*R
    print("pair",k,idx, "source eig",ec,"sample eig",es,
          "angle degrees",theta*180/np.pi, "gain",g)
beta=mean-A@mu
print("unconstrained mean-matching offset", beta)
print("bounded offset",np.clip(beta,-1.5,1.5))
Cb=np.zeros_like(C)
for idx in planes: Cb[np.ix_(idx,idx)]=C[np.ix_(idx,idx)]
eig,U=np.linalg.eigh(Cb)
T=(U/eig**.5)@U.T
print("block-whitened covariance eig",np.linalg.eigvalsh(T@C@T))
print("layer singular values")
for name in ["W1","W2","W3"]:
    print(name,np.linalg.svd(D[name],compute_uv=False))
B=D["W1"]@P
for k,idx in enumerate(planes):
    print("pair",k,"input-weight squared norm",np.linalg.norm(B[:,idx])**2,
          "source covariance-weighted norm",np.trace(B[:,idx]@C[np.ix_(idx,idx)]@B[:,idx].T))
np.savez("/work/moment_stats.npz",C=C,mean=mean,S=S,n=np.array(len(X)),planes=planes,A_initial=A,
         beta_initial=np.clip(beta,-1.5,1.5))
