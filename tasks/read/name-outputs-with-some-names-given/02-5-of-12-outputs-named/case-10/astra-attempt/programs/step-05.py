# WHY: Summarize spatial and spectral properties of the already constructed weight templates.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/transpose_templates.npz")
v=z["linear"]
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def ascii_map(a):
    chars=" .,:;irsXA253hMHGS#9B&@"
    a=a/(np.max(np.abs(a))+1e-12)
    idx=np.clip(((a+1)*.5*(len(chars)-1)).astype(int),0,len(chars)-1)
    return "\n".join("".join(chars[k] for k in row) for row in idx)
for u in [0,2,3,7,10,11]:
    t=gaussian_filter(v[u],(0,3,3))
    L=t.sum(0)
    RB=t[0]-t[2]
    # Non-overlapping 4x4 averages of weight-template coordinates.
    LL=L.reshape(16,4,16,4).mean((1,3))
    RR=RB.reshape(16,4,16,4).mean((1,3))
    print("\nUNIT",u,"luminance (dark=negative, bright-symbol=positive)")
    print(ascii_map(LL))
    print("red-minus-blue")
    print(ascii_map(RR))
    print("luminance 8x8\n",np.round(L.reshape(8,8,8,8).mean((1,3)),2))
print("\nSpectral summaries of linear templates:")
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
for u in range(12):
    p=np.abs(np.fft.fft2(v[u],axes=(-2,-1)))**2
    p=p.sum(0); p/=p.sum()
    print(u,"fx/fy RMS",np.round([np.sqrt((p*fx**2).sum()),np.sqrt((p*fy**2).sum())],4),
          "lowfreq fraction",round(p[(fx**2+fy**2)<.05**2].sum(),4))
