# WHY: Prepare diagnostic inputs from supplied images only; this does not execute any network.
import numpy as np
from scipy.ndimage import shift
X=np.load("/work/cal.npy")
offsets=[(0.,.35),(0.,-.35),(.25,0.),(-.25,0.)]
Y=[]
for i in range(48):
    im=shift(X[i].reshape(8,8),offsets[i%4],order=1,mode="grid-constant",cval=0.,prefilter=False)
    Y.append(np.clip(np.rint(im*16)/16,0,1).reshape(-1))
Y=np.array(Y,dtype=np.float64)
np.save("/work/shifted.npy",Y)
for i in range(0,48,16):
    np.save(f"/work/shifted_{i:02d}.npy",Y[i:i+16])
print("Diagnostic rows:",Y.shape)
print("Mean squared input change:",np.mean(np.sum((Y-X[:48])**2,axis=1)))
