# WHY: Compute class-weighted Gram spectra of composed convolution kernels.
# These are weight-tensor contractions, not forward passes on images.
import numpy as np
from scipy.special import ndtr
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
N=48
freq=np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r=np.hypot(fy,fx).reshape(-1)
def symbol(K,step):
    o,ci,kh,kw=K.shape
    Z=np.zeros((o,ci,N,N))
    for iy in range(kh):
        for ix in range(kw):
            Z[:,:,((iy-kh//2)*step)%N,((ix-kw//2)*step)%N]+=K[:,:,iy,ix]
    return np.fft.fft2(Z,axes=(-2,-1)).reshape(o,ci,-1).transpose(2,0,1)
def tsum(layer):
    K=W[f"conv{layer}_w"]
    if layer!=4:return K.sum(axis=(2,3))
    T=np.eye(96)
    for g in range(4):
        T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24].sum(axis=(2,3))
    return T
F=W["fc2_w"]; A=W["fc1_w"]
gate=ndtr(A.sum(1)/np.linalg.norm(A,axis=1))
D={6:(F*gate)@A}
for l in [6,5,4,3,2]:
    D[l-1]=.5*D[l]@tsum(l)
H=None
spectra={}
bands=[(0,.06),(.06,.12),(.12,.2),(.2,.35),(.35,.71)]
for l,step in [(1,1),(2,2),(3,8),(4,8),(5,8),(6,8)]:
    K=W[f"conv{l}_w"]
    if l==1:
        H=symbol(K,step)
    elif l==4:
        Z=symbol(K,step)
        HH=np.empty_like(H)
        for g in range(4):
            HH[:,g*24:(g+1)*24,:]=Z[:,g*24:(g+1)*24]@(.5*H[:,g*24:(g+1)*24,:])
        H=.5*H+HH
    else:
        H=symbol(K,step)@(.5*H)
    # Pooling is represented only by a fixed averaging symbol for this kernel analysis.
    if l==3:
        pool=((1+np.exp(2j*np.pi*4*fy))*(1+np.exp(2j*np.pi*4*fx))/4).reshape(-1)
        H=H*pool[:,None,None]
    lum=H.sum(axis=2)
    power=(abs(lum)**2).T
    denom=np.sqrt(power.mean(1))+1e-9
    # Both raw Gram energy and row-normalized Gram energy are informative structural comparisons.
    for norm in ["raw","rms"]:
        Q=D[l]@(power if norm=="raw" else power/denom[:,None])
        Q-=Q.mean(axis=0,keepdims=True)
        B=np.stack([Q[:,(r>=a)&(r<b)].mean(1) for a,b in bands],axis=1)
        diff=np.array([B[c]-B[d] for c,d in [(0,4),(3,1),(5,2),(6,7)]])
        diff/=np.linalg.norm(diff,axis=1,keepdims=True)+1e-30
        print("layer",l,norm,"pair contrast spectra; bands",bands)
        print(diff)
        spectra[f"L{l}_{norm}"]=Q
np.savez("/work/kernel_spectra.npz",**spectra)
