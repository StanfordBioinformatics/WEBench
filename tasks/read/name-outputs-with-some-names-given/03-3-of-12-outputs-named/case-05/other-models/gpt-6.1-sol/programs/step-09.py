# WHY: Smooth and summarize previously computed weight templates; no image is passed through the source network.
import numpy as np
from scipy.ndimage import gaussian_filter,zoom
b=np.load('/work/backprojections.npz')['linear']
chars=' .:-=+*#%@'
for u in [0,6,9,2,3,4,5,10]:
    sm=gaussian_filter(b[u],sigma=(0,2.2,2.2))
    lum=sm.mean(0)
    im=zoom(lum,24/64,order=1)
    scale=np.max(np.abs(im))
    ix=np.clip((im/(scale+1e-15)*.5+.5)*9,0,9).astype(int)
    print('UNIT',u,'LUMINANCE, neutral =')
    print('\n'.join(''.join(chars[j] for j in row) for row in ix))
    cells=sm.reshape(3,8,8,8,8).mean((2,4))
    print('coarse luminance\n',np.round(cells.mean(0),2))
    print('coarse red-minus-blue\n',np.round(cells[0]-cells[2],2))
