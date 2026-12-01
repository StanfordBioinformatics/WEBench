# WHY: Create diagnostic inputs only; these will not be used to select or fit weights.
import numpy as np, hashlib
rng=np.random.default_rng(814)
images=np.zeros((4,3,64,64),dtype=np.float64)
images[1]=rng.uniform(-2,2,(3,64,64))
fy=np.fft.fftfreq(64)[:,None]
fx=np.fft.fftfreq(64)[None,:]
scale=1/np.sqrt(fx*fx+fy*fy+0.025**2)
for c in range(3):
    field=np.fft.ifft2(np.fft.fft2(rng.normal(size=(64,64)))*scale).real
    field/=field.std()
    images[2,c]=np.clip(field, -2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
oval=((xx/0.6)**2+(yy/0.8)**2)<1
for c,color in enumerate([0.9,0.3,-0.5]):
    images[3,c]=np.where(oval,color,-0.65+0.25*c)+0.16*images[2,c]
images=np.clip(images,-2,2)
np.save("/work/diagnostic_inputs.npy",images)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/fixed_answer.sha256","w").write(digest)
print("Diagnostic inputs:",images.shape)
print("Fixed answer SHA256:",digest)
