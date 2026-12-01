# WHY: Incorporate exact stride/padding geometry into the weight-only spectral metric.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
Q=np.load("/work/spectral_analysis.npz")["Q"]
wc=np.einsum("ocuv,ca->oauv",S["conv1_w"],Q).reshape(32,3,15)
down=np.sqrt(np.sum(S["conv2_w"]**2,axis=(0,2,3)))
down/=np.exp(np.mean(np.log(down)))
xy=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
d=xy[:,None]-xy[None,:]
inside=np.where(np.abs(xy[:,1])<=1)[0]
centres=2*np.arange(32)
my=((centres[:,None]+xy[None,:,0]>=0)&(centres[:,None]+xy[None,:,0]<64)).astype(float)
mx=((centres[:,None]+xy[None,:,1]>=0)&(centres[:,None]+xy[None,:,1]<64)).astype(float)
overlap=(my.T@my/32)*(mx.T@mx/32)
N=256
f=np.fft.fftfreq(N)*2*np.pi
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx**2+fy**2
pixel=np.sinc(fx/(2*np.pi))**2*np.sinc(fy/(2*np.pi))**2
logr=np.log(r2+(2*np.pi/64)**2)
def covs(alpha, geometric):
    ans=[]
    for a in [alpha,alpha+.5,alpha+.5]:
        spec=np.exp(-a/2*logr)*pixel
        c=np.fft.ifft2(spec).real
        C=c[d[:,:,0]%N,d[:,:,1]%N]/c[0,0]
        if geometric: C=C*overlap
        ans.append(C)
    return np.array(ans)
def residual(p, geometric):
    Cs=covs(p[0],geometric)
    norms2=np.einsum("oai,aij,oaj,a->o",wc,Cs,wc,np.exp(p[1:]))
    return .5*np.log(norms2)-.5*np.log(down)
for geometric in [False,True]:
    r=least_squares(lambda p:residual(p,geometric),
                    [3.05,np.log(3.23),np.log(.162),np.log(.037)],
                    bounds=([1.5,-4,-7,-9],[4,3,1,1]),
                    loss="soft_l1",f_scale=.15,max_nfev=100,
                    ftol=1e-11,xtol=1e-11,gtol=1e-11)
    alpha=r.x[0]; amps=np.exp(r.x[1:])
    Cs=covs(alpha,geometric)
    As=[]; hs=[]; Ts=[]
    for C in Cs:
        T=C[np.ix_(inside,inside)]
        A=np.linalg.solve(T,C[inside,:]).T
        h=np.linalg.solve(T,np.ones(9));h/=h.sum()
        A+=(1-A.sum(axis=1))[:,None]*h
        As.append(A);hs.append(h);Ts.append(T)
    A=np.array(As);h=np.array(hs);T=np.array(Ts)
    v=np.einsum("oai,aij->oaj",wc,A)
    dc=wc.sum(axis=2)[:,:,None]*h
    hp=v-dc
    src2=np.einsum("oai,aij,oaj,a->o",wc,Cs,wc,amps)
    dc2=np.einsum("oai,aij,oaj,a->o",dc,T,dc,amps)
    hp2=np.einsum("oai,aij,oaj,a->o",hp,T,hp,amps)
    gain=np.sqrt(np.maximum(src2-dc2,0)/hp2)
    print("Padding geometry included:",geometric)
    print("alpha, metric scales:",alpha,amps)
    print("Weight-norm log residual RMS:",np.sqrt(np.mean(r.fun**2)))
    print("Zero-DC norm-matching gains:",np.round(gain,4))
    print("Left outer middle projection:\n",A[0,5].reshape(3,3))
    print("Right outer middle projection:\n",A[0,9].reshape(3,3))
    np.savez("/work/metric_"+("geometry" if geometric else "interior")+".npz",
             alpha=alpha,amps=amps,Cs=Cs,A=A,h=h,T=T,Q=Q,wc=wc,
             projected=v,gain=gain,overlap=overlap)
