# WHY: Compare composite-filter visualizations under a second, entirely weight-based linear-algebra construction.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
W=np.load("/work/weights.npz")
B=np.load("/work/spatial_backprojections.npz")
def inverse_dictionary(T,K,stride=1,dilation=1,padding=(0,0),ridge=.15):
    n,co,ny,nx=T.shape
    ci=K.shape[1]; ni=ci*stride*stride
    fy=2*np.pi*np.fft.fftfreq(ny); fx=2*np.pi*np.fft.fftfreq(nx)
    H=np.zeros((ny,nx,co,ni),complex)
    for a in range(K.shape[2]):
        for b in range(K.shape[3]):
            da=a*dilation-padding[0]; db=b*dilation-padding[1]
            phase=np.exp(1j*(fy[:,None]*(da//stride)+fx[None,:]*(db//stride)))
            for c in range(ci):
                j=c*stride*stride+(da%stride)*stride+(db%stride)
                H[:,:,:,j]+=phase[:,:,None]*K[:,c,a,b]
    Ht=H.conj().swapaxes(-1,-2)
    Y=np.fft.fft2(T,axes=(-2,-1)).transpose(2,3,1,0)
    if co<=ni:
        Gram=H@Ht
        scale=np.trace(Gram,axis1=-2,axis2=-1).real.mean()/co
        Z=Ht@np.linalg.solve(Gram+np.eye(co)*ridge*scale,Y)
    else:
        Gram=Ht@H
        scale=np.trace(Gram,axis1=-2,axis2=-1).real.mean()/ni
        Z=np.linalg.solve(Gram+np.eye(ni)*ridge*scale,Ht@Y)
    Z=np.fft.ifft2(Z.transpose(3,2,0,1),axes=(-2,-1)).real
    R=np.empty((n,ci,ny*stride,nx*stride))
    for c in range(ci):
        for a in range(stride):
            for b in range(stride):
                R[:,c,a::stride,b::stride]=Z[:,c*stride*stride+a*stride+b]
    return R
saved={}
for mode in ["rectified","signed"]:
    T=B[f"{mode}_layer3"]
    if mode=="rectified": T=np.maximum(T,0)
    T=np.repeat(np.repeat(T,2,axis=2),2,axis=3)/4
    Z=np.zeros((12,96,32,32))
    Z[:,:,7:25,7:25]=T
    for i in [3,2,1]:
        if mode=="rectified": Z=np.maximum(Z,0)
        Z=inverse_dictionary(Z,W[f"conv{i}_w"],
            stride=2 if i<3 else 1,dilation=2 if i==3 else 1,
            padding={3:(2,2),2:(2,1),1:(1,2)}[i],ridge=.15)
        Z/=np.sqrt(np.mean(Z*Z,axis=(1,2,3),keepdims=True))+1e-12
    saved[mode]=Z
    print("\nMODE",mode)
    print("central RGB",np.round(Z[:,:,40:88,40:88].mean((2,3)),3))
    for u in range(12):
        L=gaussian_filter(Z[u].mean(0),2)
        L=(L+L[:,::-1])/2
        L=zoom(L[24:104,24:104],(20/80,28/80),order=1)
        L-=np.median(L)
        q=np.quantile(np.abs(L),.98)+1e-12
        chars=np.array(list(" .:-=+*#%@"))
        idx=np.clip(np.round(4.5+4.5*L/q),0,9).astype(int)
        print("unit",u)
        print("\n".join("".join(chars[r]) for r in idx))
np.savez("/work/lower_inverse_templates.npz",**saved)
