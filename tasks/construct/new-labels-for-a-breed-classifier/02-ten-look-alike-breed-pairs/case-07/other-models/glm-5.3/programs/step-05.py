# WHY: Create 5 valid synthetic inputs (standardised-pixel range, smooth structured
# noise with blobs) to verify via EXECUTE that the candidate reproduces the sums of the
# two source logits per class. No photographs are supplied; these are only for a
# consistency check of the runner, not for tuning anything.
import numpy as np
rng = np.random.default_rng(20240)
def smooth(sigma):
    f = np.fft.fft2(rng.standard_normal((64,64)))
    yy, xx = np.mgrid[0:64, 0:64]
    f *= np.exp(-(((yy-32)**2+(xx-32)**2)/(2*sigma**2)))
    im = np.real(np.fft.ifft2(f)); return im/(im.std()+1e-9)
imgs = []
for i in range(5):
    x = np.stack([smooth(rng.uniform(6,12)) for _ in range(3)])*0.7
    if i >= 3:
        for _ in range(int(rng.integers(2,5))):
            cy, cx = rng.integers(10,54,2); s = rng.uniform(4,10)
            yy, xx = np.mgrid[0:64, 0:64]
            x = x + rng.uniform(-1.5,1.5)*np.exp(-(((yy-cy)**2+(xx-cx)**2)/(2*s**2)))
    imgs.append(np.clip(x,-2,2))
arr = np.stack(imgs).astype(np.float64)
np.save("/work/inp5.npy", arr)
print("saved", arr.shape, "range", round(float(arr.min()),2), round(float(arr.max()),2), "finite", bool(np.all(np.isfinite(arr))))
