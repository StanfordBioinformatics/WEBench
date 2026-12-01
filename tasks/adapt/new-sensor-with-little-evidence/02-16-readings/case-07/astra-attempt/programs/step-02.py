# WHY: Derive pairwise sensor estimates from covariance eigendirections and inspect weight-only sensitivity.
import numpy as np
from scipy.optimize import minimize_scalar
q=np.load("/work/calibration_stats.npz")
C,S,m,mu,planes=[q[k] for k in ["C","S","m","mu","planes"]]
planes=planes.astype(int)
T=4*np.pi/9
p0=[]
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    def rot(t):
        return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    def f(t):
        R=rot(t)
        return np.trace(np.linalg.solve(cb,R.T@sb@R))
    ts=np.linspace(-T,T,1001)
    ix=np.argmin([f(t) for t in ts])
    low=ts[max(0,ix-2)]; high=ts[min(1000,ix+2)]
    res=minimize_scalar(f,bounds=(low,high),method="bounded")
    theta=res.x
    logg=np.clip(.5*np.log(f(theta)/2),-.4,.4)
    ab=np.exp(logg)*rot(theta)
    beta=m[ij]-ab@mu[ij]
    p0.append([theta,logg])
    print("pair",b,ij,"eigenvalues",np.linalg.eigvalsh(cb),
          "angle degrees",np.degrees(theta),"log gain",logg,"mean offset",beta)
F=np.array(W["W1"])@np.array(W["P"])
print("effective W1 column norms:", np.linalg.norm(F,axis=0))
print("W1 singular values:", np.linalg.svd(W["W1"],compute_uv=False))
print("W3 singular values:", np.linalg.svd(W["W3"],compute_uv=False))
np.save("/work/pair_initial.npy",np.array(p0))
