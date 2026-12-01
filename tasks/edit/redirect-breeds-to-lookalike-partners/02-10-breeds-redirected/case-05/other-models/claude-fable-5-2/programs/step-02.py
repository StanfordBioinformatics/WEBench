# WHY: build a first probe set of generic synthetic images (flat colours, white noise, 1/f colour noise) to measure the scale/sparsity of fc1 activations and logits via EXECUTE (no network is run here)
import numpy as np
def pink(rng, alpha=1.0, chroma=0.35):
    # 1/f^alpha amplitude spectrum, random phase; luminance + weaker chroma components
    fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    amp = 1.0 / f**alpha; amp[0, 0] = 0.0
    def field():
        ph = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
        x = np.real(np.fft.ifft2(ph * amp)); return x / x.std()
    lum = field()
    img = np.stack([lum + chroma * field() for _ in range(3)])
    img = img / img.std()
    return img
rng = np.random.default_rng(12345)
X = []
X.append(np.zeros((3, 64, 64)))
X.append(np.full((3, 64, 64), 1.5))
X.append(np.full((3, 64, 64), -1.5))
g = np.zeros((3, 64, 64)); g[0] = -0.6; g[1] = 0.4; g[2] = -1.0; X.append(g)      # green-ish
b = np.zeros((3, 64, 64)); b[0] = 0.3; b[1] = -0.3; b[2] = -0.9; X.append(b)      # brown-ish
for i in range(3):
    X.append(rng.normal(size=(3, 64, 64)))
for i in range(8):
    scale = [0.6, 0.8, 1.0, 1.2][i % 4]
    mean = rng.normal(scale=0.3)
    X.append(np.clip(mean + scale * pink(rng, alpha=[1.0, 1.3][i // 4]), -2, 2))
X = np.stack(X).reshape(len(X), -1).astype(np.float64)
print(X.shape, X.min(), X.max(), X.mean(), X.std())
np.save('/work/probe1.npy', X)
