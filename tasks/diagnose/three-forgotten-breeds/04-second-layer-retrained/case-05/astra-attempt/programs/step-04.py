# WHY: Construct a fixed probe ensemble from analytic random textures, without evaluating or fitting a network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(41719)
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.rfftfreq(64)[None,:]
freq=np.sqrt(fx*fx+fy*fy); freq[0,0]=1
images=[]; meta=[]
for slope in [0.,1.,2.,3.]:
    for contrast in [0.3,0.7,1.2]:
        for i in range(16):
            a=rng.normal(size=(3,64,64))
            a=np.fft.irfft2(np.fft.rfft2(a,axes=(-2,-1))*freq[None]**(-slope),s=(64,64),axes=(-2,-1))
            a-=a.mean(axis=(1,2),keepdims=True)
            a/=a.std(axis=(1,2),keepdims=True)
            lum=a[0]
            texture=np.stack([lum+.18*a[1],lum,.9*lum+.18*a[2]])
            palettes=np.array([[.52,.43,.32],[.7,.67,.59],[.25,.24,.23],[.62,.63,.62],
                               [.8,.76,.65],[.38,.43,.31],[.5,.34,.22],[.65,.57,.50]])
            mean=4*(palettes[i%8]-.5)+rng.normal(0,.15,3)
            x=np.clip(mean[:,None,None]+contrast*texture,-2,2)
            images.append(x); meta.append((slope,contrast,i))
arr=np.array(images,dtype=np.float64)
np.save("/work/textures.npy",arr)
np.save("/work/texture_meta.npy",np.array(meta))
for b in range(12): np.save(f"/work/texture_{b:02}.npy",arr[b*16:(b+1)*16])
print(arr.shape)
