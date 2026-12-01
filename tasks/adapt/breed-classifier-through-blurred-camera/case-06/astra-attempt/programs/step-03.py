# WHY: Build analytic spatial covariance metrics and camera-composed filter Gram matrices.
# These are matrices of linear operators, not activations from any input.
import numpy as np
from scipy.ndimage import convolve1d
z = np.load("/work/source_weights.npz")
blur = z["cam_blur"]
N = 256
freq = 2*np.pi*np.fft.fftfreq(N)
wy, wx = np.meshgrid(freq, freq, indexing="ij")
r2 = wy*wy + wx*wx
coords = np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
centers = np.array([(h,w) for h in range(0,64,2) for w in range(0,64,2)])
pos = centers[:,None,:] + coords[None,:,:]
valid = np.all((pos>=0)&(pos<64),axis=2)
posc = pos.clip(0,63)
ii = posc[:,:,0]*64+posc[:,:,1]
mask = valid[:,:,None]*valid[:,None,:]
dh = np.arange(64)[:,None]-np.arange(64)[None,:]
dw = dh.copy()
out = {}
for alpha in (2.0, 2.5, 3.0):
    P = (r2+(2*np.pi/96)**2)**(-alpha/2) * np.exp(-0.20*r2)
    corr = np.fft.ifft2(P).real
    corr /= corr[0,0]
    C = corr[dh[:,None,:,None] % N, dw[None,:,None,:] % N]
    def gram(M):
        m = M.reshape(4096,4096)
        return np.mean(m[ii[:,:,None],ii[:,None,:]]*mask,axis=0)
    Gxx = gram(C)
    Cxy = convolve1d(convolve1d(C,blur,axis=2,mode="mirror"),blur,axis=3,mode="mirror")
    Gxy = gram(Cxy)
    del C
    Cyy = convolve1d(convolve1d(Cxy,blur,axis=0,mode="mirror"),blur,axis=1,mode="mirror")
    Gyy = gram(Cyy)
    del Cxy, Cyy
    a = str(alpha)
    out["Gxx_"+a], out["Gxy_"+a], out["Gyy_"+a] = Gxx,Gxy,Gyy
    # Also store the translation-invariant, interior-only metric.
    B = np.cos(freq[:,None]*np.arange(-5,6)) @ blur
    Rxy = np.fft.ifft2(P*B[:,None]*B[None,:]).real / np.fft.ifft2(P).real[0,0]
    Ryy = np.fft.ifft2(P*(B[:,None]*B[None,:])**2).real / np.fft.ifft2(P).real[0,0]
    d = coords[:,None,:]-coords[None,:,:]
    out["Ixx_"+a] = corr[d[:,:,0]%N,d[:,:,1]%N]
    out["Ixy_"+a] = Rxy[d[:,:,0]%N,d[:,:,1]%N]
    out["Iyy_"+a] = Ryy[d[:,:,0]%N,d[:,:,1]%N]
    k = z["conv1_w"].reshape(96,15)
    V = np.linalg.solve(Gyy, Gxy.T @ k.T).T
    before = np.einsum("bi,ij,bj->",k,Gxx+Gyy-Gxy-Gxy.T,k)
    after = (np.einsum("bi,ij,bj->",k,Gxx,k)
             +np.einsum("bi,ij,bj->",V,Gyy,V)
             -2*np.einsum("bi,ij,bj->",k,Gxy,V))
    energy = np.einsum("bi,ij,bj->",k,Gxx,k)
    print("alpha",alpha,"Gram eigenvalue range",np.linalg.eigvalsh(Gyy)[[0,-1]])
    print("operator relative errors before/after",np.sqrt(before/energy),np.sqrt(after/energy))
    print("filter norm multiplier",np.linalg.norm(V)/np.linalg.norm(k),"max coefficient",abs(V).max())
np.savez("/work/operator_metrics.npz", **out)
