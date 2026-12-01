# WHY: Inspect spatial red--blue and luminance contrasts in weight-only filters for the three warm units.
import numpy as np
from scipy.ndimage import gaussian_filter as gf
t=np.load('/work/ctrtmpl.npy')
t=gf(t,(0,0,2.4,2.4))
# Focus on contrast among the three rather than the RGB part they all share.
g=t[[1,2,7]];g=g-g.mean(0)
chars=" .:-=+*#%@"
for key,img in [('lum',g.mean(1)),('red-blue',g[:,0]-g[:,2]),('green vs purple',g[:,1]-.5*(g[:,2]+g[:,0]))]:
 low=img[:,7:-7:4,7:-7:3]
 print(key, '1,2,7 left to right')
 ims=((low/(np.std(low)*2.65)+1)*4.9).astype(int).clip(0,9)
 for rs in zip(*ims): print(' | '.join(''.join(chars[c] for c in row) for row in rs))
