# WHY: Validate candidate initialization fingerprints using independent weight coordinates and high-frequency weight structure.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; b=a['b1']
idx=[0,1,26,27,28,55,756,757,782,783]
np.set_printoptions(precision=6,suppress=True,linewidth=170)
for seed in [2438,1103,1469]:
    z=np.random.RandomState(seed).randint(0,2**32,size=9420,dtype=np.uint32)
    v=((z&0xffffff).astype(float)/2**24*2-1)/28
    D=v[:9408].reshape(12,784)
    R=A-D
    print('seed',seed)
    print('update at corners\n',R[:,idx])
    H=A-gaussian_filter(A.reshape(12,28,28),(0,.7,.7)).reshape(12,784)
    print('residual-initialization correlation',np.sum(H*D,axis=1)/np.sqrt(np.sum(H*H,axis=1)*np.sum(D*D,axis=1)))
print('column mean-square by image row',np.mean(A.reshape(12,28,28)**2,axis=(0,2)))
