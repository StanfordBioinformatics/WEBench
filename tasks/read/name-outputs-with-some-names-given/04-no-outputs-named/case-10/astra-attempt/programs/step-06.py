# WHY: Apply a regularized inverse weight dictionary to previously computed composite filters.
# No network behavior, images, or measured activations are used as targets.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
W=np.load("/work/weights.npz")
B=np.load("/work/spatial_backprojections.npz")
K=W["conv1_w"]
N=64
fy=np.fft.fftfreq(N)*2*np.pi
fx=fy.copy()
H=np.zeros((N,N,32,12),dtype=np.complex128)
for c in range(3):
    for a in range(3):
        for b in range(5):
            phase=np.exp(1j*(fy[:,None]*(a//2)+fx[None,:]*(b//2)))
            H[:,:,:,c*4+(a%2)*2+b%2]+=phase[:,:,None]*K[:,c,a,b]
Ht=H.conj().swapaxes(-1,-2)
Gram=Ht@H
scale=np.trace(Gram,axis1=-2,axis2=-1).real.mean()/12
saved={}
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for mode in ["rectified","signed"]:
    T=B[f"{mode}_layer1"]
    if mode=="rectified": T=np.maximum(T,0)
    Y=np.zeros((12,32,N,N))
    y0=(N-T.shape[2])//2; x0=(N-T.shape[3])//2
    Y[:,:,y0:y0+T.shape[2],x0:x0+T.shape[3]]=T
    Yf=np.fft.fft2(Y,axes=(-2,-1)).transpose(2,3,1,0)
    for ridge in [.01,.2]:
        Xf=np.linalg.solve(Gram+np.eye(12)*(scale*ridge),Ht@Yf)
        Xphase=np.fft.ifft2(Xf.transpose(3,2,0,1),axes=(-2,-1)).real
        X=np.zeros((12,3,2*N,2*N))
        for c in range(3):
            for a in range(2):
                for b in range(2):
                    X[:,c,a::2,b::2]=Xphase[:,c*4+a*2+b]
        X=X[:,:,2*y0:2*y0+95,2*x0:2*x0+93]
        saved[f"{mode}_{ridge}"]=X
        print("\n",mode,"ridge",ridge)
        print("central RGB means",np.round(X[:,:,20:76,20:74].mean((2,3)),3))
        if ridge==.01:
            for u in range(12):
                L=gaussian_filter(X[u].mean(0),1.5)
                L=(L+L[:,::-1])/2
                L=zoom(L[15:80,14:79],(22/65,28/65),order=1)
                L-=np.median(L)
                q=np.quantile(np.abs(L),.98)+1e-12
                chars=np.array(list(" .:-=+*#%@"))
                idx=np.clip(np.round(4.5+4.5*L/q),0,9).astype(int)
                print("unit",u)
                print("\n".join("".join(chars[r]) for r in idx))
np.savez("/work/inverse_filter_templates.npz",**saved)
