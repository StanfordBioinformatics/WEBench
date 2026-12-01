# WHY: Repeat the weight-only padding diagnostic with a positive-definite metric.
import numpy as np
from scipy.optimize import nnls
s=np.load("/work/source_weights.npz")
w=s["conv1_w"]
u=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
u/=np.linalg.norm(u,axis=1,keepdims=True)
v=np.einsum("kc,ocij->okij",u,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=xy[:,None,:]-xy[None,:,:]
keep=np.flatnonzero(np.abs(xy[:,1])<=1)
centers=np.array([(2*y,2*x) for y in range(32) for x in range(32)])
mask=np.all((centers[:,None,:]+xy[None,:,:]>=0)&
            (centers[:,None,:]+xy[None,:,:]<64),axis=2).astype(float)
G=mask.T@mask/len(mask)
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
a2=s["conv2_w"]**2
down=(a2/a2.sum(axis=(1,2,3))[:,None,None,None]).sum(axis=(0,2,3))
down/=down.mean()
best={}
for alpha in np.arange(1.5,3.51,0.1):
    for blur in np.arange(0.25,0.851,0.05):
        spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
        spec[0,0]=0
        cov=np.fft.ifft2(spec).real
        cov/=cov[0,0]
        C=cov[d[:,:,0]%N,d[:,:,1]%N]
        dc=np.einsum("oci,ij,ocj->oc",v,G,v)
        q=np.einsum("oci,ij,ocj->oc",v,G*C,v)
        A=np.concatenate([dc,q],axis=1)
        for mix in [0.,0.5,0.7,1.]:
            target=1-mix+mix*down
            amps,_=nnls(A,target)
            rms=np.sqrt(np.mean((A@amps-target)**2))
            if mix not in best or rms<best[mix][0]:
                best[mix]=(rms,alpha,blur,amps,C)
save={"xy":xy,"keep":keep,"G":G,"u":u,"down":down}
for mix,(rms,alpha,blur,amps,C) in best.items():
    print("gain-proxy mixture",mix,"best RMS",round(rms,5),
          "alpha",round(alpha,3),"blur",round(blur,3),"amps",np.round(amps,4))
    amps=amps.copy()
    amps[3:]=np.maximum(amps[3:],0.005)
    Q=np.zeros((45,45))
    for c in range(3):
        Q[c*15:(c+1)*15,c*15:(c+1)*15]=G*(amps[c]+amps[c+3]*C)
    kk=np.concatenate([keep+c*15 for c in range(3)])
    H=Q[np.ix_(kk,kk)]
    R=Q[kk,:]
    Acon=np.kron(np.eye(3),np.ones((1,9)))
    Bcon=np.kron(np.eye(3),np.ones((1,15)))
    HiAT=np.linalg.solve(H,Acon.T)
    correction=HiAT@np.linalg.inv(Acon@HiAT)
    T=np.linalg.solve(H,R)
    T+=correction@(Bcon-Acon@T)
    vf=v.reshape(32,45)
    p=vf@T.T
    src=np.einsum("oi,ij,oj->o",vf,Q,vf)
    dst=np.einsum("oi,ij,oj->o",p,H,p)
    err=src+dst-2*np.einsum("oi,ij,oj->o",p,R,vf)
    print("projected/source norm:",np.round(np.sqrt(dst/src),3))
    print("relative squared kernel error:",np.round(err/src,3))
    label=str(int(10*mix))
    save["Q_"+label]=Q
    save["T_"+label]=T
    save["params_"+label]=np.r_[alpha,blur,amps]
np.savez("/work/geometry_metrics.npz",**save)
