# WHY: Summarize existing EXECUTE measurements and inspect supplied pixels directly; no network or fitting procedure is run.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom

z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(17,32)])
q = softmax(z.astype(np.float64), axis=-1).reshape(15,2,8,8)
for name, ids in [
    ("gamma", [0,1]),
    ("contrast", [2,3]),
    ("grayscale", [4]),
    ("reduced scale", [5,6,7]),
    ("rotations", [8,9]),
    ("48px crops", [10,11,12,13,14])
]:
    a = q[ids].mean(axis=(0,1))
    print(name, "\n", np.round(a,3), "\nargmax", a.argmax(axis=1).tolist())
np.save("/work/extended_probabilities.npy", q)

p=(np.load("/work/photos.npy")+2)/4
print("Mean RGB by photograph:", np.round(p.mean(axis=(2,3)),3))
ramp = np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for j in [0,3,5]:
    lum=(p[j]*np.array([0.299,0.587,0.114])[:,None,None]).sum(axis=0)
    thumb=zoom(lum,(0.5,1),order=1,prefilter=False)
    lo,hi=np.quantile(thumb,[0.02,0.98])
    idx=np.rint(np.clip((thumb-lo)/(hi-lo),0,1)*(len(ramp)-1)).astype(int)
    print("\nContrast-normalized luminance thumbnail, breed",j)
    for row in idx:
        print("".join(ramp[row]))
