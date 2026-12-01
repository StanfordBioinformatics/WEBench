# WHY: Compose early convolution kernels algebraically and measure their
# Fourier power. Class coefficients come only from higher-layer weight products.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C={}
for l in range(1,7):
    a=W[f"conv{l}_w"]
    if l==4:
        b=np.zeros((96,96,3,3))
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=b
    C[l]=a.sum((2,3))
C[4]+=np.eye(96)
V=W["fc2_w"]-W["fc2_w"].mean(0)
D={}
d=V@W["fc1_w"]
for l in [6,5,4,3,2,1]:
    D[l]=d/(np.linalg.norm(d)/np.sqrt(12))
    d=d@C[l]

def compose(upper,lower,spacing):
    o,i,kh,kw=upper.shape
    _,rgb,h,w=lower.shape
    z=np.zeros((o,rgb,h+(kh-1)*spacing,w+(kw-1)*spacing))
    for y in range(kh):
        for x in range(kw):
            q=np.einsum("oi,ichw->ochw",upper[:,:,y,x],lower,optimize=True)
            z[:,:,y*spacing:y*spacing+h,x*spacing:x*spacing+w]+=q
    return z
K={1:np.asarray(W["conv1_w"])}
K[2]=compose(W["conv2_w"],K[1],2)
K[3]=compose(W["conv3_w"],K[2],8)
saved={}
freq=np.fft.fftfreq(64)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
rad=np.sqrt(fx*fx+fy*fy)
masks=[(rad<.06),((rad>=.06)&(rad<.15)),((rad>=.15)&(rad<.3)),(rad>=.3)]
for l,k in K.items():
    lum=k.sum(1)
    F=np.fft.fft2(lum,s=(64,64))
    power=np.abs(F)**2
    colour=np.fft.fft2(k-k.mean(1,keepdims=True),s=(64,64))
    cp=np.sum(abs(colour)**2,1)
    # Per-filter energy fractions, plus total energy and horizontal-vertical bias.
    norm=power.sum((1,2))+1e-12
    desc=np.stack([power[:,m].sum(1)/norm for m in masks]+[
        cp.sum((1,2))/(norm+cp.sum((1,2))),
        (power*(fx*fx-fy*fy)).sum((1,2))/norm,
        np.sqrt(norm)/64],axis=1)
    z=D[l]@desc
    saved[f"k{l}"]=k
    saved[f"d{l}"]=D[l]
    saved[f"desc{l}"]=desc
    print("layer",l,"columns low, midlow, midhigh, high, chromatic fraction, horizontal-frequency bias, total lum norm\n",z)
np.savez("/work/spectral_weights.npz",**saved)
