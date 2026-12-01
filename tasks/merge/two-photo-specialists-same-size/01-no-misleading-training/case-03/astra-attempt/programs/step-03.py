# WHY: Inspect weight-derived channel suppression and prepare four synthetic diagnostic images for EXECUTE only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for p in ['base','A','B']:
    print('\n',p)
    cw=W[p+'_conv6_w'].reshape(128,-1)
    fw=W[p+'_fc1_w']
    ow=W[p+'_fc2_w']; ow=ow-ow.mean(axis=0)
    print('conv6 row means:',cw.mean(axis=1))
    print('conv6 biases:',W[p+'_conv6_b'])
    print('fc1 column norms:',np.linalg.norm(fw,axis=0))
    print('fc1 row means:',fw.mean(axis=1))
    print('centered fc2 column norms:',np.linalg.norm(ow,axis=0))
rng=np.random.default_rng(205)
images=np.empty((4,3,64,64),dtype=np.float64)
images[0]=0
images[1]=rng.uniform(-2,2,size=(3,64,64))
from scipy.ndimage import gaussian_filter
noise=rng.standard_normal((3,64,64))
images[2]=np.clip(gaussian_filter(noise,(0,2,2))*8,-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[3]=np.stack([1.5*xx,1.5*yy,np.sin(xx*8)*np.cos(yy*8)])
np.save('/work/probes.npy',images)
