# WHY: Integrate bounded sensor parameters using only the supplied mean and
# covariance and deployment mean/covariance. No classifier is evaluated.
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
D=np.load("/work/source_arrays.npz")
mu=D["mu"]; P=D["P"]; C=np.linalg.inv(P)@np.linalg.inv(P)
X=D["deploy_x"]; n=len(X); m=X.mean(0); scatter=(X-m).T@(X-m)
planes=D["planes"].astype(int)
lo=-4*np.pi/9; hi=-lo
np.set_printoptions(precision=5,suppress=True,linewidth=160)
saved={}
for b,ij in enumerate(planes):
    u=qmc.Sobol(4,scramble=True,seed=73921+b).random_base2(19)
    theta=lo+(hi-lo)*u[:,0]
    ell=-.4+.8*u[:,1]
    beta=-1.5+3*u[:,2:]
    co=np.cos(theta); si=np.sin(theta); invg=np.exp(-ell)
    cb=C[np.ix_(ij,ij)]; Q=np.linalg.inv(cb)
    sb=scatter[np.ix_(ij,ij)]
    # Inverse transformed deployment mean minus the source mean.
    d=m[ij][None,:]-beta
    r0=invg*(co*d[:,0]+si*d[:,1])-mu[ij[0]]
    r1=invg*(-si*d[:,0]+co*d[:,1])-mu[ij[1]]
    meanquad=n*(Q[0,0]*r0*r0+2*Q[0,1]*r0*r1+Q[1,1]*r1*r1)
    # A^{-T} Q A^{-1}, for the centered deployment scatter term.
    q00=invg**2*(co*co*Q[0,0]-2*co*si*Q[0,1]+si*si*Q[1,1])
    q11=invg**2*(si*si*Q[0,0]+2*co*si*Q[0,1]+co*co*Q[1,1])
    q01=invg**2*(co*si*(Q[0,0]-Q[1,1])+(co*co-si*si)*Q[0,1])
    scatterquad=q00*sb[0,0]+2*q01*sb[0,1]+q11*sb[1,1]
    logw=-2*n*ell-.5*(meanquad+scatterquad)
    w=np.exp(logw-logsumexp(logw))
    param=np.column_stack([theta,ell,beta])
    saved[f"param{b}"]=param
    saved[f"weight{b}"]=w
    avg=w@param
    sd=np.sqrt(w@((param-avg)**2))
    def quant(v,p):
        ix=np.argsort(v)
        return np.interp(p,np.cumsum(w[ix]),v[ix])
    print("pair",b,ij,"quadrature ESS",1/np.sum(w*w))
    print("  theta mean/sd (deg)",avg[0]*180/np.pi,sd[0]*180/np.pi,
          "q05,q50,q95",quant(theta,[.05,.5,.95])*180/np.pi)
    print("  mean loggain/beta",avg[1:],"sd",sd[1:])
    print("  P(theta<0)",w[theta<0].sum(),
          "rotation coherence",np.hypot(w@co,w@si))
np.savez("/work/pair_quadrature.npz",**saved)
np.savez("/work/sensor_stats.npz",C=C,mean=m,scatter=scatter,n=np.array(n))
