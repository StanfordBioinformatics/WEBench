# WHY: Calculate pairwise moment-based sensor calibration quantities, using no network evaluations or behavioral targets.
import numpy as np
D=np.load("/work/source_arrays.npz")
C=np.linalg.inv(D["P"].T@D["P"])
X=D["deploy_x"]
m=X.mean(0)
S=np.cov(X,rowvar=False,ddof=1)
planes=D["planes"].astype(int)
for b,ij in enumerate(planes):
    Cb=C[np.ix_(ij,ij)]; Sb=S[np.ix_(ij,ij)]
    ec,vc=np.linalg.eigh(Cb); es,vs=np.linalg.eigh(Sb)
    phi_c=np.arctan2(vc[1,-1],vc[0,-1])
    phi_s=np.arctan2(vs[1,-1],vs[0,-1])
    theta=(phi_s-phi_c+np.pi/2)%np.pi-np.pi/2
    g=np.sqrt(np.trace(Sb)/np.trace(Cb))
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    beta=m[ij]-g*R@D["mu"][ij]
    print("pair",b,ij,"source mean",D["mu"][ij],"new mean",m[ij])
    print("source covariance",Cb,"new covariance",Sb,sep="\n")
    print("source eigenvalues",ec,"new eigenvalues",es)
    print("moment angle (degrees)",np.degrees(theta),"gain",g,"offset",beta)
    print("raw-coordinate first-layer column norms",np.linalg.norm((D["W1"]@D["P"])[:,ij],axis=0))
np.savez("/work/moments.npz",C=C,mean=m,S=S,planes=planes,n=np.array(len(X)))
