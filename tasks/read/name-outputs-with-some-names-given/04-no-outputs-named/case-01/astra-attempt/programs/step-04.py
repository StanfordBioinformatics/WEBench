# WHY: Describe learned kernels themselves by spatial and colour statistics;
# these are properties of weight tensors, not responses to test images.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
c=np.asarray(W["conv1_w"])
lum=c.sum(axis=1)/np.sqrt(3)
dc=c.sum((2,3))
for i in range(32):
    fft=np.fft.fft2(c[i],s=(32,32),axes=(-2,-1))
    pow=(np.abs(fft)**2).sum(0)
    fy=np.fft.fftfreq(32)[:,None]
    fx=np.fft.fftfreq(32)[None,:]
    rr=fx*fx+fy*fy
    rms=np.sqrt((pow*rr).sum()/pow.sum())
    chrom=1-np.sum(lum[i]**2)/np.sum(c[i]**2)
    print("\nfilter",i,"RGB DC",np.round(dc[i],2),
          "frequency RMS",round(float(rms),3),"chromatic energy",round(float(chrom),3))
    print(lum[i])
# Show class connections using the stable rectified formula, with filter columns
# standardized only for visibility.
D=np.load("/work/algebraic_signatures.npz")
p=D["centered_norm0_rect1"]
z=(p-p.mean(0))/np.maximum(p.std(0),1e-12)
print("\nRectified backward-map associations; rows are units, columns filters")
print(np.round(z,1))
np.savez("/work/conv1_descriptors.npz",lum=lum,dc=dc,associations=z)
