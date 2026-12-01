# WHY: Project source kernels through a camera-only linear operator, using weight-space least squares.
import numpy as np
from scipy.signal import convolve2d
from scipy.integrate import quad
from scipy.special import betaln
S=np.load("/work/source_weights.npz")
Q=np.load("/work/weight_coordinates.npz")
T=np.load("/work/kernel_metric.npz")
coef=T["coef"]; lengths=T["lengths"]; colors=T["colors"]
bases=[(ci,ell) for ci in range(2) for ell in lengths]

def covariance(pos):
    d2=np.sum((pos[:,None]-pos[None,:])**2,axis=-1)
    return sum(c*np.kron(colors[ci],np.exp(-d2/(2*ell**2)))
               for c,(ci,ell) in zip(coef,bases) if c>1e-12)

mu=Q["shift0"]
pmean=(mu+2)/4
mix=S["cam_mix"]; gain=float(S["cam_gain"][0]); gamma=S["cam_gamma"]
blur=np.outer(S["cam_blur"],S["cam_blur"])
# Phase-averaged mosaic kernels: R from upper-left, B from lower-right,
# G from the average of the two off-diagonal samples.
mosa=np.zeros((3,3,3))
mosa[0,:2,:2]=.25
mosa[2,1:,1:]=.25
for ay in range(2):
    for ax in range(2):
        mosa[1,1-ay,2-ax]+=.125
        mosa[1,2-ay,1-ax]+=.125
bk=np.array([convolve2d(blur,m) for m in mosa])
p13=np.array([(y,x) for y in range(-6,7) for x in range(-6,7)])
C13=covariance(p13)
mixkern=np.array([(mix[j,:,None,None]*bk[j]).ravel() for j in range(3)])
v_mix=np.einsum("ij,jk,ik->i",mixkern,C13,mixkern)/16
m_mix=mix@pmean
qmean=[]; slopes=[]; qvar=[]
for j in range(3):
    m=float(m_mix[j]); v=min(float(v_mix[j]),.9*m*(1-m))
    k=m*(1-m)/v-1
    aa=m*k; bb=(1-m)*k
    logB=betaln(aa,bb)
    def integ(power, order):
        def fun(t):
            dens=np.exp((aa-1)*np.log(t)+(bb-1)*np.log1p(-t)-logB)
            response=min(gain*t,1.)**gamma[j]
            return dens*(t**order)*(response**power)
        return quad(fun,0.,1.,points=[1/gain],epsabs=2e-9,limit=150)[0]
    mq=integ(1,0); tq=integ(1,1)
    qmean.append(mq)
    slopes.append((tq-m*mq)/v)
    qvar.append(integ(2,0)-mq*mq)
qmean=np.array(qmean); slopes=np.array(slopes)
cam_center=4*qmean-2
# Noise after response, evaluated from camera coefficients at the inferred colour centre.
mexp=np.minimum(gain*m_mix,1.)
noisevar=16*(gamma*mexp**(gamma-1))**2*(S["cam_noise"][0]**2+S["cam_noise"][1]**2*mexp)
noisevar+=16/(12*255**2)

pos=np.array([(y,x) for y in range(-7,8) for x in range(-7,8)])
C=covariance(pos)
E=np.zeros((27,3,15,15))
t=0
for j in range(3):
    for dy in range(-1,2):
        for dx in range(-1,2):
            E[t,:,dy+1:dy+14,dx+1:dx+14]=slopes[j]*mix[j,:,None,None]*bk[j]
            t+=1
Ef=E.reshape(27,-1)
V=np.zeros((32,3,15,15)); V[:,:,6:9,5:10]=S["conv1_w"]
Vf=V.reshape(32,-1)
G=Ef@C@Ef.T
N=np.diag(np.repeat(noisevar,9))
K=np.linalg.solve(G+N+1e-7*np.eye(27),Ef@C@Vf.T).T
signal=K@G@K.T
cross=Vf@C@Ef.T@K.T
srcgram=Vf@C@Vf.T
quality=np.diag(cross)/np.sqrt(np.diag(srcgram)*np.diag(signal))
rawbias=S["conv1_b"]+S["conv1_w"].sum((2,3))@mu-K.reshape(32,3,3,3).sum((2,3))@cam_center
print("Camera-only colour centre:",np.round(qmean,4))
print("Camera slopes:",np.round(slopes,4),"noise variances:",np.round(noisevar,5))
print("Kernel projection correlations:",np.round(quality,3))
print("Projection kernel norms:",np.round(np.linalg.norm(K,axis=1),3))
corr=signal/np.sqrt(np.outer(np.diag(signal),np.diag(signal)))
np.fill_diagonal(corr,-1)
print("Projected nearest correlations:",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
np.savez("/work/camera_projection.npz",kernels=K.reshape(32,3,3,3),bias=rawbias,
         signal_gram=signal,cross_gram=cross,source_gram=srcgram,
         camera_gram=G,camera_noise=N,cam_center=cam_center,
         mu0=mu,slopes=slopes,qmean=qmean,basis=Ef,input_metric=C,
         basis_pos=pos,quality=quality)
