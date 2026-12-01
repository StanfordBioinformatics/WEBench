# WHY: Compute spectral norms and colour decomposition of weight tensors only.
# These diagnostics concern filter coefficients, not network behavior on inputs.
import numpy as np
S = np.load("/work/source_weights.npz")
w = S["conv1_w"].reshape(32,3,15)
luma = w.sum(axis=1)/np.sqrt(3)
chroma = w-luma[:,None,:]/np.sqrt(3)
print("index, luma squared norm, chroma squared norm, downstream squared norm")
down = np.sum(S["conv2_w"]**2,axis=(0,2,3))
print(np.c_[np.arange(32),np.sum(luma*luma,axis=1),
            np.sum(chroma*chroma,axis=(1,2)),down])
for i in (8,10,18,22,30):
    print("filter",i,"RGB kernels:\n",np.round(w[i].reshape(3,3,5),3))
N=512
om = 2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(om,om,indexing="ij")
coords=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
d=coords[:,None,:]-coords[None,:,:]
for alpha in (2.,2.25,2.5,2.75,3.):
    p=(xx*xx+yy*yy+(2*np.pi/64)**2)**(-alpha/2)
    c=np.fft.ifft2(p).real
    c=c/c[0,0]
    C=c[d[:,:,0]%N,d[:,:,1]%N]
    L=np.einsum("oi,ij,oj->o",luma,C,luma)
    H=np.einsum("oci,ij,ocj->o",chroma,C,chroma)
    print("\nalpha",alpha)
    for rho in (.8,.9,.95,.98):
        E=(1+2*rho)*L+(1-rho)*H
        print("rho",rho,"coefficient norms",np.round(np.sqrt(E),2))
        balance = np.log(E/down)
        print("spread of log(spectral energy / conv2 energy)",
              np.std(balance), "median spectral energy",np.median(E))
