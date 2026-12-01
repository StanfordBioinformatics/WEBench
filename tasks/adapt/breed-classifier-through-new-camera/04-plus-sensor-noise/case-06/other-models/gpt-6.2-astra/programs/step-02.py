# WHY: Inspect spatial/luminance patterns and colour sums of the first-layer filters and how the second layer uses them.
import numpy as np
w=W['conv1_w']
a=w.sum(axis=1)
wc=W['conv2_w']
for j in range(32):
    print('%02d:'%j,'color',w[j].sum(axis=(-2,-1)).round(2),'bias',round(W['conv1_b'][j],2),'lum',str(a[j].round(2)).replace('\n',''), 'conv2 norm/dc=',np.round([np.linalg.norm(wc[:,j]),np.linalg.norm(wc[:,j].sum(axis=(-2,-1)))],2))
print('colour transform, standardized units, first derivative at .5')
C=W['cam_gamma'][:,None]*W['cam_gain']*W['cam_mix']
print(C)
print(np.linalg.inv(C))
