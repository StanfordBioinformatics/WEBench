# WHY: Generate 5 valid synthetic test inputs (standardised-pixel-range smooth noise
# with colour blobs) so EXECUTE can compare the already-built candidates against the
# source's implied pair decision. No weights are fitted from these results.
import numpy as np

rng = np.random.default_rng(12345)

def smooth_noise(sigma):
    # low-pass filtered white noise in Fourier domain
    f = np.fft.fft2(rng.standard_normal((64, 64)))
    yy, xx = np.mgrid[0:64, 0:64]
    r2 = ((yy-32)**2 + (xx-32)**2)
    f *= np.exp(-r2 / (2*sigma**2))
    img = np.real(np.fft.ifft2(f))
    img /= (img.std() + 1e-9)
    return img

imgs = []
for i in range(5):
    if i < 3:
        x = np.stack([smooth_noise(8) for _ in range(3)])
        x = x * 0.7
    else:
        # a few bright/dark gaussian blobs on a smooth background
        base = np.stack([smooth_noise(10) for _ in range(3)]) * 0.4
        for _ in range(rng.integers(2, 5)):
            cy, cx = rng.integers(10, 54, 2)
            s = rng.uniform(4, 10)
            amp = rng.uniform(-1.5, 1.5)
            yy, xx = np.mgrid[0:64, 0:64]
            base += amp * np.exp(-(((yy-cy)**2 + (xx-cx)**2) / (2*s**2)))
        x = base
    x = np.clip(x, -2, 2)  # valid standardised pixel range
    imgs.append(x.astype(np.float64))

arr = np.stack(imgs)
np.save("/work/inp5.npy", arr)
print("saved", arr.shape, "min", arr.min(), "max", arr.max())
