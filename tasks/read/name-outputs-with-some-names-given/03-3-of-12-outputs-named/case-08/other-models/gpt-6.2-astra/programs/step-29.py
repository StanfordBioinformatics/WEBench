# WHY: Inspect the weight-direction difference between the two smooth-gray units and compare path treatments.
import numpy as np
from scipy.ndimage import gaussian_filter as gf
for mode in ['ctr','lin','pos']:
 t=np.load('/work/'+mode+'tmpl.npy')
 t=gf(t[9]-t[11],(0,2.4,2.4))
 g=np.stack([t.mean(0),t[0]-t[2],t[1]-.5*(t[0]+t[2])])
 low=g[:,5:-5:4,5:-5:3]
 print(mode,'9 minus 11: luminance | R-B | G-(R+B)/2')
 ims=((low/(low.std((1,2),keepdims=True)*2.65)+1)*4.9).astype(int).clip(0,9)
 for rs in zip(*ims):print(' | '.join(''.join(' .:-=+*#%@'[c] for c in row) for row in rs))
