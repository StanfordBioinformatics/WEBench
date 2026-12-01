# WHY: Compute parameter-only covariance contractions and scalar rectifier/max-pool
# moment formulas. No network is evaluated on an input, and no behavioral targets
# or examples are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
code = r'''
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
W=np.load('/work/source_weights.npz')
T=np.load('/work/centers_refined.npz')
ROOT2PI=np.sqrt(2*np.pi)
def phi(x): return np.exp(-.5*x*x)/ROOT2PI
def rm(mu,sd):
    sd=np.maximum(sd,1e-10)
    a=mu/sd; p=ndtr(a); f=phi(a)
    mean=sd*f+mu*p
    var=np.maximum((sd*sd+mu*mu)*p+mu*sd*f-mean*mean,1e-12)
    return mean,var,p
def sigmas(mean,mu):
    return np.array([brentq(lambda s: rm(b,s)[0]-m,1e-8,20.)
                     for m,b in zip(mean,mu)])
gx,gw=leggauss(24)
def rectcov(C,mu):
    n=len(mu)
    sd=np.sqrt(np.maximum(np.diag(C[0,0]),1e-12))
    scale=sd[:,None]*sd[None,:]
    ai=(mu/sd)[:,None]; aj=(mu/sd)[None,:]
    means,vars_,_=rm(mu,sd)
    out=np.empty_like(C)
    # Process one spatial row at a time to keep temporary arrays small.
    for y in range(C.shape[0]):
        rho=np.clip(C[y]/scale,-1+1e-9,1-1e-9)
        ang=np.arcsin(rho)
        cdf=ndtr(ai)*ndtr(aj)+np.zeros_like(rho)
        integ=np.zeros_like(rho)
        for x,w in zip(gx,gw):
            th=.5*ang*(x+1)
            st=np.sin(th); ct2=np.maximum(np.cos(th)**2,1e-15)
            integ+=w*np.exp(-(ai*ai+aj*aj-2*ai*aj*st)/(2*ct2))
        cdf+=ang*integ/(4*np.pi)
        one=np.maximum(1-rho*rho,1e-15); sq=np.sqrt(one)
        e2=(mu[:,None]*mu[None,:]+rho*scale)*cdf
        e2+=mu[:,None]*sd[None,:]*phi(aj)*ndtr((ai-rho*aj)/sq)
        e2+=mu[None,:]*sd[:,None]*phi(ai)*ndtr((aj-rho*ai)/sq)
        e2+=scale*sq*np.exp(-(ai*ai+aj*aj-2*rho*ai*aj)/(2*one))/(2*np.pi)
        out[y]=e2-means[:,None]*means[None,:]
    np.fill_diagonal(out[0,0],vars_)
    return out
def rescale(C,sd):
    old=np.sqrt(np.maximum(np.diag(C[0,0]),1e-15))
    d=sd/old
    return C*d[:,None]*d[None,:]
def full_kernel(i):
    k=W[f'conv{i}_w']
    if i==4:
        z=np.zeros((96,96,3,3))
        for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24]
        return z
    return k.copy()
def con_cov(C,k,stride=1,dilation=1,residual=False):
    Ht,Wt,inc,_=C.shape
    K=np.zeros((Ht,Wt,k.shape[0],inc))
    for y in range(k.shape[2]):
        for x in range(k.shape[3]):
            dy=(y-k.shape[2]//2)*dilation
            dx=(x-k.shape[3]//2)*dilation
            K[-dy%Ht,-dx%Wt]+=k[:,:,y,x]
    if residual: K[0,0]+=np.eye(inc)
    F=np.fft.fft2(K,axes=(0,1))
    S=np.fft.fft2(C,axes=(0,1))
    Y=F@S@F.conj().swapaxes(-1,-2)
    return np.fft.ifft2(Y,axes=(0,1)).real[::stride,::stride].copy()
# Fixed translation-invariant coefficient metric, with a natural-image-like
# low-frequency spectrum; not estimated from images.
n=64
freq=np.fft.fftfreq(n)*n
f2=freq[:,None]**2+freq[None,:]**2
spec=(.6/(1+f2/.5**2)**1.25+.3/(1+f2/3.**2)**1.5+
      .1/(1+f2/12.**2)**2)
spatial=np.fft.ifft2(spec).real
spatial/=spatial[0,0]
color=.85*np.ones((3,3))+.15*np.eye(3)
C0=spatial[:,:,None,None]*color
saved={}
Cpre=con_cov(C0,full_kernel(1),stride=2)
sd1=sigmas(T['c1'],T['beta1'])
Cpre=rescale(Cpre,sd1)
C1=rectcov(Cpre,T['beta1'])
saved.update(sd1=sd1,C1=C1)
print('stage1 scale',np.round(np.quantile(sd1,[0,.5,1]),3),flush=True)
Cpre=con_cov(C1,full_kernel(2),stride=2)
sd2=sigmas(T['c2'],T['beta2'])
Cpre=rescale(Cpre,sd2)
C2=rectcov(Cpre,T['beta2'])
saved.update(sd2=sd2,D2=ndtr(T['beta2']/sd2))
print('stage2 scale',np.round(np.quantile(sd2,[0,.5,1]),3),flush=True)
Cpre=con_cov(C2,full_kernel(3),dilation=2)
diag=np.diag(Cpre[0,0])
rho=(2*np.diag(Cpre[1,0])+2*np.diag(Cpre[0,1])+
     np.diag(Cpre[1,1])+np.diag(Cpre[1,-1]))/(6*diag)
rho=np.clip(rho,0,.98)
# Equicorrelated four-way maximum, using its analytic density.
vx,vw=leggauss(100); vx=9*vx; vw=9*vw
vdens=4*phi(vx)*ndtr(vx)**3
def poolmom(mu,sd,r):
    s=sd*np.sqrt(1-r); t=max(sd*np.sqrt(r),1e-8)
    a=mu+s*vx
    mm,vv,pp=rm(a,t)
    weights=vw*vdens
    m=np.sum(weights*mm)
    var=np.sum(weights*(vv+mm*mm))-m*m
    gate=np.sum(weights*pp)
    curve=np.sum(weights*phi(a/t)/t)
    return m,var,gate,curve
sd3=np.array([brentq(lambda s:poolmom(b,s,r)[0]-m,1e-5,10.)
              for m,b,r in zip(T['c3'],T['beta3'],rho)])
stats=np.array([poolmom(b,s,r) for b,s,r in zip(T['beta3'],sd3,rho)])
Cpre=rescale(Cpre,sd3)
Cavg=np.zeros((8,8,96,96))
for y in range(8):
    for x in range(8):
        for ay in range(2):
            for ax in range(2):
                for by in range(2):
                    for bx in range(2):
                        Cavg[y,x]+=Cpre[(2*y+ay-by)%16,(2*x+ax-bx)%16]/16
sav=np.sqrt(np.maximum(np.diag(Cavg[0,0]),1e-10))
gate3=stats[:,2]
C3=rectcov(Cavg,ndtri(np.clip(gate3,.01,.99))*sav)
C3=rescale(C3,np.sqrt(stats[:,1]))
saved.update(sd3=sd3,D3=gate3,curve3=stats[:,3],rho3=rho)
print('stage3 scale/rho/gate medians',np.median(sd3),np.median(rho),np.median(gate3),flush=True)
Cpre=con_cov(C3,full_kernel(4),residual=True)
mu4=T['c3']+T['beta4']
sd4=sigmas(T['c4'],mu4)
Cpre=rescale(Cpre,sd4)
C4=rectcov(Cpre,mu4)
saved.update(sd4=sd4,D4=ndtr(mu4/sd4))
print('stage4 scale/gate medians',np.median(sd4),np.median(saved['D4']),flush=True)
Cpre=con_cov(C4,full_kernel(5))
sd5=sigmas(T['c5'],T['beta5'])
Cpre=rescale(Cpre,sd5)
C5=rectcov(Cpre,T['beta5'])
saved.update(sd5=sd5,D5=ndtr(T['beta5']/sd5))
print('stage5 scale',np.round(np.quantile(sd5,[0,.5,1]),3),flush=True)
# Last-layer second moments, accounting explicitly for vertical padding.
k6=full_kernel(6)[:,:,:,0]
cp=[]; mp=[]; cv=[]; gp=[]
for p in range(8):
    inds=[r for r in range(7) if 0<=p+r-3<8]
    mu=W['conv6_b']+sum(k6[:,:,r]@T['c5'] for r in inds)
    V=np.zeros((128,128))
    for r in inds:
        for s in inds:
            V+=k6[:,:,r]@C5[(r-s)%8,0]@k6[:,:,s].T
    V=(V+V.T)/2
    sd=np.sqrt(np.maximum(np.diag(V),1e-12))
    mm,vv,dd=rm(mu,sd)
    CC=rectcov(V[None,None],mu)[0,0]
    cp.append(V);mp.append(mm);cv.append(CC);gp.append(dd)
cp=np.array(cp);mp=np.array(mp);cv=np.array(cv);gp=np.array(gp)
mean6=mp.mean(axis=0)
total6=cv.mean(axis=0)+np.cov(mp,rowvar=False,bias=True)
pre6=con_cov(C5,full_kernel(6))
sd6=np.sqrt(np.diag(cp.mean(axis=0)))
pre6=rescale(pre6,sd6)
stat6=rectcov(pre6,T['beta6'])
stat6=rescale(stat6,np.sqrt(np.maximum(np.diag(cv.mean(axis=0)),1e-12)))
within=total6-stat6.mean(axis=(0,1))
ev,U=np.linalg.eigh((within+within.T)/2)
within=(U*np.maximum(ev,0))@U.T
tilt=within@W['attn_q']
saved.update(sd6=sd6,D6=gp.mean(axis=0),mean6=mean6,
             attention_shift=tilt,within6=within,C5=C5)
print('stage6 scale',np.round(np.quantile(sd6,[0,.5,1]),3),flush=True)
print('stage6 center/attention correction quantiles',
      np.round(np.quantile(mean6,[0,.5,1]),3),
      np.round(np.quantile(tilt,[0,.5,1]),3),flush=True)
print('attention quadratic scale',float(W['attn_q']@within@W['attn_q']),flush=True)
# First target layer: four translated copies of each original conv1 filter.
positions=[(2,2),(2,5),(5,2),(5,5)]
E=np.zeros((128,3,8,8))
for s,(y,x) in enumerate(positions):
    E[s*32:(s+1)*32,:,y-1:y+2,x-2:x+3]=W['conv1_w']
E=E.reshape(128,192)
coords=[(c,y,x) for c in range(3) for y in range(8) for x in range(8)]
metric=np.array([[color[a[0],b[0]]*spatial[(a[1]-b[1])%64,(a[2]-b[2])%64]
                  for b in coords] for a in coords])
raw=E@metric@E.T
raw=rescale(raw[None,None],np.tile(sd1,4))
Ct=rectcov(raw,np.tile(T['beta1'],4))[0,0]
saved.update(Ct=Ct,E=E,positions=np.array(positions))
np.savez('/work/moment_parameters.npz',**saved)
'''
open('/work/moment_parameters.py','w').write(code)
exec(compile(code,'/work/moment_parameters.py','exec'))
