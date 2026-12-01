# WHY: Create output-independent Fourier phase-scrambled controls for portraits 0..7.
# This is image processing only, not network execution or optimization.
import numpy as np
P=np.load('/work/portraits.npy').reshape(32,16,3,64,64)
rng=np.random.default_rng(673902)
controls=[]
for n in range(8):
    batch=[]
    for j in range(16):
        x=P[n,j].astype(float)
        z=rng.normal(size=(64,64))
        phase=np.fft.rfft2(z)
        phase/=np.maximum(np.abs(phase),1e-15)
        phase[0,0]=1
        a=np.fft.irfft2(np.fft.rfft2(x,axes=(-2,-1))*phase,
                       s=(64,64),axes=(-2,-1))
        batch.append(np.clip(a,-2,2).astype(np.float32))
    batch=np.array(batch)
    np.save(f'/work/scrambled_{n}.npy',batch)
    controls.append(batch)
np.save('/work/scrambled.npy',np.array(controls))
print("Saved eight matched control batches:",np.array(controls).shape)
