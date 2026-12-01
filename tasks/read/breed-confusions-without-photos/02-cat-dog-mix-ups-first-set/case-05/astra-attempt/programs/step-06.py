# WHY: Inspect first-layer spatial coefficients and frequency-resolved weight products; these are filter properties, not image evaluations.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
W=np.load("/work/source_weights.npz")
K=W["conv1_w"];L=K.sum(1)
for k in range(32):
    print("filter",k,"luminance kernel")
    print(L[k]/max(np.linalg.norm(L[k]),1e-9))
# Spatial Fourier symbols of convolution weights. Used only in weight products.
def symbol(l,wy,wx):
    a=W[f"conv{l}_w"]
    kh,kw=a.shape[2:]
    dilation=2 if l==3 else 1
    phase=np.exp(-1j*dilation*(wy*(np.arange(kh)-(kh-1)/2)[:,None]+wx*(np.arange(kw)-(kw-1)/2)[None,:]))
    b=np.einsum("oiyx,yx->oi",a,phase)
    if l==4:
        r=np.eye(96,dtype=complex)
        for g in range(4): r[g*24:(g+1)*24,g*24:(g+1)*24]+=b[g*24:(g+1)*24]
        b=r
    return b
head=(W["fc2_w"]-W["fc2_w"].mean(0))@W["fc1_w"]
freqs=[(0,0),(.25,0),(0,.25),(.5,0),(0,.5),(.5,.5),(1,0),(0,1),(1,1),(1.5,0),(0,1.5)]
for wy,wx in freqs:
    t=head.astype(complex)
    for l in [6,5,4,3,2]:
        b=symbol(l,wy,wx)
        b=b-b.mean(0,keepdims=True)-b.mean(1,keepdims=True)+b.mean()
        t=t@b
    print("freq",wy,wx,"relative norms",np.round(np.linalg.norm(t,axis=1)/np.linalg.norm(head,axis=1),2))
