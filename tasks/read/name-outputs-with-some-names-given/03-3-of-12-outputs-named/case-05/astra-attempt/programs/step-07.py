# WHY: Compute Fourier power descriptors of composed convolution weights at multiple spatial scales.
# Only kernels are Fourier-transformed and multiplied; no image is supplied or evaluated.
import numpy as np
W=dict(np.load("/work/weights_copy.npz"))
D=dict(np.load("/work/descriptors1.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
n=32
ff=np.fft.fftfreq(n)
fy,fx=np.meshgrid(ff,ff,indexing="ij")
fy=fy.ravel();fx=fx.ravel()
rad=np.sqrt(fx*fx+fy*fy)
bands=[rad<.065,(rad>=.065)&(rad<.13),(rad>=.13)&(rad<.25),(rad>=.25)&(rad<.4),rad>=.4]
F=W["fc2_w"]-W["fc2_w"].mean(0)
up={6:F@W["fc1_w"]}
for i in [6,5,4,3,2]:up[i-1]=up[i]@D[f"K{i}"]
B=None
saved={}
for i,step in [(1,1),(2,2),(3,8)]:
    C=W[f"conv{i}_w"]
    kh,kw=C.shape[-2:]
    yy,xx=np.meshgrid(np.arange(kh)-kh//2,np.arange(kw)-kw//2,indexing="ij")
    phase=np.exp(-2j*np.pi*step*(fy[:,None]*yy.ravel()+fx[:,None]*xx.ravel()))
    H=np.einsum("pk,oik->poi",phase,C.reshape(C.shape[0],C.shape[1],-1),optimize=True)
    B=H if B is None else np.einsum("poi,pij->poj",H,B,optimize=True)
    gray=B.sum(2)/np.sqrt(3)
    power=np.abs(gray)**2
    power=power/np.maximum(power.mean(0,keepdims=True),1e-15)
    desc=np.array([power[bb].mean(0) for bb in bands]).T
    # Additional directional power balance.
    desc=np.c_[desc,power[np.abs(fx)>2*np.abs(fy)].mean(0)-power[np.abs(fy)>2*np.abs(fx)].mean(0)]
    desc=(desc-desc.mean(0))/np.maximum(desc.std(0),1e-12)
    A=up[i];A=A/np.linalg.norm(A,axis=1,keepdims=True)
    score=A@desc/np.sqrt(A.shape[1])
    print("Layer",i,"frequency bands low -> high, then horizontal-vertical balance")
    print(score)
    saved[f"layer{i}"]=score
np.savez("/work/spectral_weight_descriptors.npz",**saved)
