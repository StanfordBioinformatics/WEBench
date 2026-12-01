# WHY: Normalize individual feature dictionaries by the first-layer weight Gram matrix, then compare class-weight mixtures.
import numpy as np
from scipy.ndimage import gaussian_filter
W=np.load("/work/weights.npz")
T=np.load("/work/individual_feature_dictionaries.npz")["lower_templates"]
K=W["conv1_w"]; N=64
f=np.fft.fftfreq(N)*2*np.pi
H=np.zeros((N,N,32,12),complex)
for c in range(3):
    for a in range(3):
        for b in range(5):
            phase=np.exp(1j*(f[:,None]*(a//2)+f[None,:]*(b//2)))
            H[:,:,:,c*4+(a%2)*2+b%2]+=phase[:,:,None]*K[:,c,a,b]
Ht=H.conj().swapaxes(-1,-2); G=Ht@H
scale=np.trace(G,axis1=-2,axis2=-1).real.mean()/12
Y=np.zeros((128,32,N,N))
y0=(N-T.shape[2])//2; x0=(N-T.shape[3])//2
Y[:,:,y0:y0+T.shape[2],x0:x0+T.shape[3]]=T
Yf=np.fft.fft2(Y,axes=(-2,-1)).transpose(2,3,1,0)
Xf=np.linalg.solve(G+np.eye(12)*scale*.01,Ht@Yf)
Xp=np.fft.ifft2(Xf.transpose(3,2,0,1),axes=(-2,-1)).real
X=np.zeros((128,3,128,128))
for c in range(3):
    for a in range(2):
        for b in range(2):
            X[:,c,a::2,b::2]=Xp[:,c*4+a*2+b]
X=X[:,:,2*y0:2*y0+95,2*x0:2*x0+93]
X/=np.sqrt(np.mean(X*X,axis=(1,2,3),keepdims=True))+1e-12
features=np.c_[X.mean((2,3)),X[:,:,20:76,20:74].mean((2,3))]
C=W["fc2_w"]-W["fc2_w"].mean(0)
D=C@W["fc1_w"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
out={}
for mode in ["signed","centered","positive"]:
    A=D.copy()
    if mode=="centered": A-=A.mean(1,keepdims=True)
    if mode=="positive":
        A=np.maximum(A,0); A/=A.sum(1,keepdims=True)
    R=A@features; R-=R.mean(0)
    out[mode]=R
    print("\n",mode,"columns whole RGB, central RGB, whole R-B, central R-B")
    print(np.c_[R,R[:,0]-R[:,2],R[:,3]-R[:,5]])
np.savez("/work/individual_inverse_color_summary.npz", feature_descriptors=features,**out)
