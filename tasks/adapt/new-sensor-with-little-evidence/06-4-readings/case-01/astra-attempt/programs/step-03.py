# WHY: Numerically integrate a bounded sensor model using only source/deployment means and covariances.
# No network outputs or hidden activations are computed.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C=M["C"]; m=M["mean"]; S=M["cov"]; mu=D["mu"]
planes=M["planes"]; n=4; T=(n-1)*S
rng=np.random.default_rng(718392)
N=400000
theta_samples=np.empty((N,6))
loggain_samples=np.empty((N,6))
beta_samples=np.empty((N,12))

def nodes(k,lo,hi):
    v,w=leggauss(k)
    return lo+(hi-lo)*(v+1)/2, w/2
tn,tw=nodes(160,-4*np.pi/9,4*np.pi/9)
qn,qw=nodes(48,-0.4,0.4)
bn,bw=nodes(28,-1.5,1.5)
tt,qq=np.meshgrid(tn,qn,indexing="ij")
t=tt.ravel(); q=qq.ravel()
g=np.exp(q); co=np.cos(t); si=np.sin(t)
aw=(tw[:,None]*qw[None,:]).ravel()
bb0,bb1=np.meshgrid(bn,bn,indexing="ij")
bb=np.stack([bb0.ravel(),bb1.ravel()],axis=1)
bweights=(bw[:,None]*bw[None,:]).ravel()
ng=len(t); nb=len(bb)

for b,idx in enumerate(planes):
    cb=C[np.ix_(idx,idx)]
    qi=np.linalg.inv(cb)
    tb=T[np.ix_(idx,idx)]
    # K=(g^2 R C R^T)^(-1), with the specified orientation of each pair.
    k00=(co*co*qi[0,0]-2*co*si*qi[0,1]+si*si*qi[1,1])/(g*g)
    k11=(si*si*qi[0,0]+2*co*si*qi[0,1]+co*co*qi[1,1])/(g*g)
    k01=(co*si*(qi[0,0]-qi[1,1])+(co*co-si*si)*qi[0,1])/(g*g)
    am0=g*(co*mu[idx[0]]-si*mu[idx[1]])
    am1=g*(si*mu[idx[0]]+co*mu[idx[1]])
    e0=m[idx[0]]-am0[:,None]-bb[None,:,0]
    e1=m[idx[1]]-am1[:,None]-bb[None,:,1]
    tr=k00*tb[0,0]+2*k01*tb[0,1]+k11*tb[1,1]
    logp=(-2*n*q-0.5*tr+np.log(aw))[:,None]+np.log(bweights)[None,:]
    logp=logp-0.5*n*(k00[:,None]*e0**2+2*k01[:,None]*e0*e1+k11[:,None]*e1**2)
    logp-=logsumexp(logp)
    p=np.exp(logp)
    pm=p.sum(axis=1)
    pmtheta=pm.reshape(len(tn),len(qn)).sum(axis=1)
    mean_theta=np.dot(pm,t)
    sd_theta=np.sqrt(np.dot(pm,(t-mean_theta)**2))
    eb=p.sum(axis=0)@bb
    eb2=p.sum(axis=0)@(bb**2)
    print("pair",b,"theta mean/sd deg",np.rad2deg([mean_theta,sd_theta]),
          "P(theta<0)",pmtheta[tn<0].sum(),
          "gain mean/sd",np.dot(pm,g),np.sqrt(np.dot(pm,g*g)-np.dot(pm,g)**2),
          "beta mean/sd",eb,np.sqrt(eb2-eb**2))
    cdf=np.cumsum(p.ravel())
    cdf[-1]=1.
    ix=np.searchsorted(cdf,rng.random(N))
    ai=ix//nb; bi=ix%nb
    theta_samples[:,b]=t[ai]
    loggain_samples[:,b]=q[ai]
    beta_samples[:,idx]=bb[bi]
    del e0,e1,logp,p,cdf
np.savez("/work/pair_sensor_samples.npz",
         theta=theta_samples,loggain=loggain_samples,beta=beta_samples)
print("Saved",N,"joint draws from pairwise moment-model quadrature.")
