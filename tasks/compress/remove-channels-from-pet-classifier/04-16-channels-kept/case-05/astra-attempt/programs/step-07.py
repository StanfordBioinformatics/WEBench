# WHY: Inspect alternative covariance metrics derived from weights and stored BN statistics, not image activations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr
S=np.load('/work/source_weights.npz')
G=np.load('/work/geometry_initial.npz')
A=G['A'].reshape(128,128,7)
gam=G['gam']
g5=S['bn5_gamma'].astype(float);b5=S['bn5_beta'].astype(float)
t=b5/g5
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
p=ndtr(t)
mean=g5*(phi+t*p)
second=g5*g5*((1+t*t)*p+t*phi)
var=second-mean*mean
W5=S['conv5_w'].reshape(128,-1).astype(float)
W5/=np.linalg.norm(W5,axis=1,keepdims=True)
corr=W5@W5.T
# A PSD, weight-derived channel metric: leading normalized polynomial products,
# with the remaining diagonal variance retained as an isotropic residual.
Ch=np.outer(g5*p,g5*p)*corr + .5*np.outer(g5*phi,g5*phi)*corr**2
Ch+=np.diag(var-np.diag(Ch))
np.save('/work/channel_prior.npy',Ch)
print("BN5-derived variance range",np.percentile(var,[0,25,50,75,100]))
print("channel-prior eigenvalue range",np.linalg.eigvalsh(Ch)[[0,-1]])
V=S['fc1_w'].astype(float)*gam
Qh=np.load('/work/output_metric.npz')['Qh']
Vw=Qh@V
for channel_mode in ['diagonal','weight_correlated']:
    Cch=np.diag(var) if channel_mode=='diagonal' else Ch
    ec,U=eigh(Cch)
    Csqrt=(U*np.sqrt(ec))@U.T
    for rho in [0.,.4,.6,.8]:
        T=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
        et,Ut=eigh(T)
        Ts=(Ut*np.sqrt(et))@Ut.T
        X=np.einsum('ict,cd,ts->ids',A,Csqrt,Ts).reshape(128,-1)
        K=X@X.T
        ek,Uk=eigh(K)
        R=(Uk*np.sqrt(ek))@Uk.T
        norms=np.linalg.norm(R,axis=1)
        NR=R/norms[:,None]
        desired=(gam/norms)**2
        baseline=np.median(desired)
        alpha=np.linalg.solve((NR@NR.T)**2,desired-baseline)
        C=baseline*np.eye(128)+NR.T@(alpha[:,None]*NR)
        ev,U=eigh(C)
        print(channel_mode,"rho",rho,"correction eigen min/max",np.round(ev[[0,-1]],3),
              "baseline",round(baseline,3))
        if ev.min()<=0: continue
        Cs=(U*np.sqrt(ev))@U.T
        N=(R@Cs)/gam[:,None]
        gram=N@N.T
        s=np.linalg.svd(Vw@N,compute_uv=False)
        off=gram[np.triu_indices(128,1)]
        print("   cosine percentiles",np.round(np.percentile(off,[0,10,50,90,100]),3),
              "linear weight-product rank8 energy",round(float(sum(s[:8]**2)/sum(s**2)),5))
        np.savez(f'/work/metric_{channel_mode}_{rho:.1f}.npz',N=N,R=R,C=C,
                 Cch=Cch,T=T)
