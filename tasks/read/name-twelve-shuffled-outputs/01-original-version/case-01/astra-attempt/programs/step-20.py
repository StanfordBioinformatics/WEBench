# WHY: Measure multi-scale spectral structure of local two-layer weight kernels as an independent texture descriptor.
import numpy as np
B=np.load("/work/conv2_profiles.npy")
yy=np.fft.fftfreq(32)[:,None];xx=np.fft.fftfreq(32)[None,:]
rr=np.sqrt(xx*xx+yy*yy)
masks=[rr<.10,(rr>=.10)&(rr<.22),(rr>=.22)&(rr<.35),rr>=.35]
for mode in ["signed","positive"]:
    a=W["conv2_w"].copy()
    if mode=="positive":a=np.maximum(a,0)
    K=np.zeros((64,3,11,9))
    for y in range(5):
        for x in range(3):
            K[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icuv->ocuv",a[:,:,y,x],W["conv1_w"])
    g=K.sum(axis=1)
    spec=np.abs(np.fft.fft2(g,s=(32,32)))**2
    total=spec.sum(axis=(1,2))
    band=np.stack([(spec*m).sum(axis=(1,2))/total for m in masks],axis=1)
    anis=(spec*(xx*xx-yy*yy)).sum(axis=(1,2))/(spec*(xx*xx+yy*yy)).sum(axis=(1,2))
    coherence=np.sqrt(((spec*(xx*xx-yy*yy)).sum(axis=(1,2)))**2+
                      ((spec*(2*xx*yy)).sum(axis=(1,2)))**2)/(spec*(xx*xx+yy*yy)).sum(axis=(1,2))
    X=np.column_stack([band,anis,coherence])
    X=(X-X.mean(axis=0))/X.std(axis=0)
    Z=B@X;Z=(Z-Z.mean(axis=0))/Z.std(axis=0)
    print(mode,"very coarse, coarse, medium, fine, vertical bias, orientation coherence")
    for i in range(12):print(i,Z[i].round(2))
