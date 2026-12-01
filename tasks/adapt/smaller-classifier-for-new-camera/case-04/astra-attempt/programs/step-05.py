# WHY: Derive camera-only affine calibration and least-squares kernel projections from supplied weights.
import numpy as np
from scipy.signal import convolve2d
S=np.load("/work/source_weights.npz")
gain=float(S["cam_gain"][0]); gamma=S["cam_gamma"]
# Exact scalar integrals for s uniform on [0,1], u=min(gain*s,1)**gamma.
eu=1-1/gain+1/(gain*(gamma+1))
eu2=1-1/gain+1/(gain*(2*gamma+1))
esu=(1-1/gain**2)/2+1/(gain**2*(gamma+2))
a=(esu-.5*eu)/(eu2-eu**2)
d=.5-a*eu
inv=np.linalg.inv(S["cam_mix"])
M=inv@np.diag(a)
offset=inv@(2*a+4*d)-2
print("Camera inverse linear matrix:\n",M)
print("Camera inverse offset:",offset)

# Fourier symbols of the supplied blur and the source/target kernel supports.
n=96
freq=np.fft.fftfreq(n)*2*np.pi
fy,fx=np.meshgrid(freq,freq,indexing="ij")
t=np.arange(-5,6)
bh=np.einsum("t,tyx->yx",S["cam_blur"],np.exp(1j*t[:,None,None]*fy))
bw=np.einsum("t,tyx->yx",S["cam_blur"],np.exp(1j*t[:,None,None]*fx))
blur=(bh*bw).real
ys,xs=np.meshgrid(np.arange(-1,2),np.arange(-1,2),indexing="ij")
basis=np.exp(1j*(ys.ravel()[:,None,None]*fy+xs.ravel()[:,None,None]*fx))
# A fixed low-frequency metric: optical transfer squared, with a small floor.
metric=(blur**2 + .002)
metric/=metric.sum()
w=S["conv1_w"]
old_y,old_x=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
oldbasis=np.exp(1j*(old_y.ravel()[:,None,None]*fy+old_x.ravel()[:,None,None]*fx))
oldsymbol=np.einsum("oik,kyx->oiyx",w.reshape(32,3,15),oldbasis)

# Kernel-space inverse blur, with noise regularization and a DC constraint.
design=basis*blur[None]
normal=np.einsum("kyx,lyx,yx->kl",design.conj(),design,metric).real
noise=float(np.sum(S["cam_noise"]**2))
ridge=.03*noise*np.trace(normal)/9
normal+=ridge*np.eye(9)
rhs=np.einsum("kyx,oiyx,yx->oik",design.conj(),oldsymbol,metric).real
ones=np.ones((9,1))
kkt=np.block([[normal,ones],[ones.T,np.zeros((1,1))]])
rhs2=np.concatenate([rhs,w.sum((2,3))[...,None]],axis=2)
projected=np.linalg.solve(kkt,rhs2.reshape(-1,10).T).T[:,:9].reshape(32,3,3,3)
cam_w=np.einsum("oiyx,ij->ojyx",projected,M)
cam_b=S["conv1_b"]+np.einsum("oi,i->o",w.sum((2,3)),offset)

# Weight geometry after projection; these are kernel comparisons, not activations.
for name,ww in [("source",w),("projected",projected),("camera",cam_w)]:
    z=ww.reshape(32,-1); norm=np.linalg.norm(z,axis=1)
    g=z@z.T/np.outer(norm,norm); np.fill_diagonal(g,-1)
    print(name,"norm quantiles",np.round(np.quantile(norm,[0,.25,.5,.75,1]),3),
          "nearest cosine",np.round(np.quantile(g.max(1),[0,.25,.5,.75,1]),3))
np.savez("/work/camera_projection.npz",M=M,offset=offset,
         projected=projected,camera_w=cam_w,camera_b=cam_b,metric=metric,
         freq=freq)
