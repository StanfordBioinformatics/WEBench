# WHY: Analyze the sensor's mean/covariance transformation equations using summary statistics only.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
mu, C = S["mu"], E["C"]
planes = E["planes"].astype(int)
X = E["deploy_x"]
m = X.mean(axis=0)
D = (X-m).T @ (X-m) / (len(X)-1)
np.savez("/work/moments.npz", mean=m, covariance=D, n=np.float64(len(X)))
np.set_printoptions(precision=5, suppress=True)
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    db = D[np.ix_(ij,ij)]
    lc, uc = np.linalg.eigh(cb)
    ld, ud = np.linalg.eigh(db)
    ac = np.arctan2(uc[1,-1],uc[0,-1])
    ad = np.arctan2(ud[1,-1],ud[0,-1])
    angle = (ad-ac+np.pi/2)%np.pi-np.pi/2
    gain = np.sqrt(np.trace(db)/np.trace(cb))
    print("pair",b,ij)
    print(" source mean",mu[ij],"target sample mean",m[ij])
    print(" source eigenvalues",lc,"target sample eigenvalues",ld)
    print(" covariance rotation degrees",np.rad2deg(angle),"trace gain",gain)
    print(" covariances",cb,db,sep="\n")
    # A weight-only first-layer sensitivity, not a network evaluation.
    V = S["W1"] @ S["P"]
    print("first-layer column norm",np.linalg.norm(V[:,ij],axis=0))
