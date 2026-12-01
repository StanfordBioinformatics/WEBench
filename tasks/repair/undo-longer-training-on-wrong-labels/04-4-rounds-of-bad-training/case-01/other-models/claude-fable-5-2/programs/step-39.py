# WHY: Build 16 unusual stress inputs (flat grey/black/white/coloured fields, low/high contrast noise, stripes, checkerboard, gradients) to check via EXECUTE that the repaired head stays well-behaved for atypical feature mass. No network is run here.
import numpy as np
rng = np.random.default_rng(7)
def std(img01): return ((np.clip(img01,0,1)*255).round()/255 - 0.5)/0.25
yy, xx = np.mgrid[0:64,0:64]/63.0
imgs = []
imgs.append(np.full((3,64,64), 0.5))                               # 0 flat grey
imgs.append(np.zeros((3,64,64)))                                   # 1 black
imgs.append(np.ones((3,64,64)))                                    # 2 white
imgs.append(np.stack([0.2*np.ones((64,64)), 0.6*np.ones((64,64)), 0.2*np.ones((64,64))]))   # 3 green
imgs.append(np.stack([0.3*np.ones((64,64)), 0.4*np.ones((64,64)), 0.8*np.ones((64,64))]))   # 4 blue
imgs.append(np.stack([0.8*np.ones((64,64)), 0.3*np.ones((64,64)), 0.2*np.ones((64,64))]))   # 5 red
imgs.append(0.5 + 0.03*rng.standard_normal((3,64,64)))             # 6 low-contrast noise
imgs.append(0.5 + 0.35*rng.standard_normal((3,64,64)))             # 7 high-contrast white noise
imgs.append(np.repeat(((np.floor(yy*16) % 2))[None], 3, 0))        # 8 horizontal stripes
imgs.append(np.repeat(((np.floor(xx*8) % 2))[None], 3, 0))         # 9 vertical stripes
imgs.append(np.repeat((((np.floor(yy*8)+np.floor(xx*8)) % 2))[None], 3, 0))  # 10 checkerboard
imgs.append(np.repeat(xx[None], 3, 0))                             # 11 horizontal gradient
imgs.append(np.stack([yy, 0.5*np.ones((64,64)), 1-yy]))            # 12 colour gradient
r = np.sqrt((xx-0.5)**2+(yy-0.5)**2)
imgs.append(np.repeat((r<0.3).astype(float)[None], 3, 0))          # 13 white disc on black
imgs.append(np.stack([0.75*(r<0.3)+0.3*(r>=0.3), 0.5*(r<0.3)+0.45*(r>=0.3), 0.25*(r<0.3)+0.2*(r>=0.3)]))  # 14 orange disc on green
imgs.append(0.5 + 0.2*np.sin(40*xx+25*yy)[None]*np.ones((3,1,1)))  # 15 diagonal sinusoid
X = np.array([std(i).reshape(-1) for i in imgs], dtype=np.float64)
np.save('/work/stress.npy', X)
print(X.shape, X.min(), X.max())
