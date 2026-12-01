# WHY: Derive pairwise covariance alignment estimates and sampling uncertainty from summary statistics only.
import numpy as np
D=np.load("/work/source_arrays.npz")
mu=D["mu"]; P=D["P"]; X=D["deploy_x"]; planes=D["planes"].astype(int)
C=np.linalg.inv(P)@np.linalg.inv(P).T
m=X.mean(axis=0); S=(X-m).T@(X-m)/3
np.set_printoptions(precision=5,suppress=True)
for b,idx in enumerate(planes):
    cb=C[np.ix_(idx,idx)]; sb=S[np.ix_(idx,idx)]
    ev,u=np.linalg.eigh(cb); fv,v=np.linalg.eigh(sb)
    ac=np.arctan2(u[1,1],u[0,1]); ad=np.arctan2(v[1,1],v[0,1])
    theta=(ad-ac+np.pi/2)%np.pi-np.pi/2
    gain=np.sqrt(np.trace(sb)/np.trace(cb))
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    bhat=m[idx]-gain*R@mu[idx]
    print("pair",b,idx,"source eig",ev,"deploy eig",fv)
    print(" angles source/deploy/diff deg",np.rad2deg([ac,ad,theta]),"trace gain",gain,"mean-based offset",bhat)
    print(" source mean",mu[idx],"deploy mean",m[idx])
print("relative off-block source covariance")
B=np.zeros_like(C)
for idx in planes: B[np.ix_(idx,idx)]=C[np.ix_(idx,idx)]
print(np.linalg.norm(C-B)/np.linalg.norm(C))
np.savez("/work/moments.npz",C=C,mean=m,cov=S,n=np.array(4),planes=planes)
