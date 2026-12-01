# WHY: Decompose first-layer weight energy into luminance and chromatic components.
import numpy as np
A=np.load("/work/weights_copy.npz")
P=np.load("/work/filter_directions.npz")
F=A["conv1_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
L=F.sum(1)/np.sqrt(3)
L0=L-L.mean((1,2),keepdims=True)
chrom=F-L[:,None]/np.sqrt(3)
lum_edge=np.linalg.norm(L0.reshape(32,-1),axis=1)
chrom_edge=chrom-chrom.mean((2,3),keepdims=True)
chrom_edge=np.linalg.norm(chrom_edge.reshape(32,-1),axis=1)
# Spectral and orientation summaries of luminance filter weights.
spec=np.abs(np.fft.fft2(L0,s=(32,32)))**2
fy=np.fft.fftfreq(32)[:,None]
fx=np.fft.fftfreq(32)[None,:]
r=np.sqrt(fx**2+fy**2)
den=spec.sum((1,2))+1e-15
freq=(spec*r).sum((1,2))/den
orient=(spec*(fx**2-fy**2)/(r**2+1e-15)).sum((1,2))/den
print("channel | luminance edge norm | chromatic edge norm | mean frequency | horizontal/vertical balance")
print(np.c_[np.arange(32),lum_edge,chrom_edge,freq,orient])
props=np.c_[lum_edge,chrom_edge,lum_edge*freq,lum_edge*orient]
for name in P.files:
    T=P[name]
    C=T@props
    C/=np.maximum(np.linalg.norm(C,axis=0,keepdims=True),1e-15)
    print(name,"[luminance edges, chromatic edges, high-frequency luminance, orientation]\n",C)
for k in [0,7,18,25,28]:
    print("conv1",k,"RGB coefficients\n",np.round(F[k],2))
np.savez("/work/early_filter_properties.npz",lum_edge=lum_edge,chrom_edge=chrom_edge,freq=freq,orient=orient)
