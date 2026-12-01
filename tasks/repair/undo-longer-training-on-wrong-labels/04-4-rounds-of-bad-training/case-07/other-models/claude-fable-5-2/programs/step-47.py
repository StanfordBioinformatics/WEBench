# WHY: Build a small stress set of 8 synthetic inputs with unusual statistics (high-contrast noise, saturated colours, strong textures, near-uniform images) to compare source and final answer through EXECUTE and make sure the repaired head does not behave pathologically at high or low feature magnitudes. Inputs only.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(4242)
H=W=64
def pink(beta):
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(W)[None,:]
    f = np.sqrt(fx**2+fy**2); f[0,0]=1
    s = (rng.normal(size=(H,W))+1j*rng.normal(size=(H,W)))/f**beta; s[0,0]=0
    im = np.real(np.fft.ifft2(s)); return (im-im.mean())/im.std()
imgs = []; desc = []
imgs.append(np.clip(0.5 + 0.35*np.stack([pink(1.0) for _ in range(3)]), 0, 1)); desc.append('high-contrast colour pink noise')
imgs.append(np.clip(0.5 + 0.45*rng.normal(size=(3,H,W)), 0, 1)); desc.append('white noise, strong')
imgs.append(np.clip(np.stack([0.5 + 0.4*np.sign(pink(1.5))]*3), 0, 1)); desc.append('binary blobs black/white')
yy, xx = np.mgrid[0:H,0:W]
stripes = 0.5 + 0.4*np.sin(xx*0.8 + 0.3*yy)
imgs.append(np.clip(np.stack([stripes, stripes*0.9, stripes*0.7]), 0, 1)); desc.append('diagonal stripes, warm')
imgs.append(np.clip(np.stack([np.full((H,W),0.95), np.full((H,W),0.94), np.full((H,W),0.92)]) + 0.01*rng.normal(size=(3,H,W)), 0, 1)); desc.append('near-uniform white')
imgs.append(np.clip(np.stack([np.full((H,W),0.06), np.full((H,W),0.06), np.full((H,W),0.07)]) + 0.01*rng.normal(size=(3,H,W)), 0, 1)); desc.append('near-uniform black')
g = gaussian_filter(rng.normal(size=(H,W)), 1.0); g = (g-g.mean())/g.std()
imgs.append(np.clip(np.stack([0.75+0.12*g, 0.6+0.12*g, 0.4+0.1*g]), 0, 1)); desc.append('tan fur-like texture full frame')
g2 = gaussian_filter(rng.normal(size=(H,W)), 0.8); g2 = (g2-g2.mean())/g2.std()
imgs.append(np.clip(np.stack([0.9+0.08*g2, 0.9+0.08*g2, 0.88+0.08*g2]), 0, 1)); desc.append('white fur-like texture full frame')
P = np.stack(imgs); X = ((P-0.5)/0.25).reshape(8,-1)
np.save('/work/probes3.npy', X)
for i,dsc in enumerate(desc): print(i, dsc)
print(X.shape, X.min(), X.max())
