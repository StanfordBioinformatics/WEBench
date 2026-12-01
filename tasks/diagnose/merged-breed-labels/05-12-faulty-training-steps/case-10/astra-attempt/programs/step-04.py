# WHY: Build predetermined synthetic inputs for permitted EXECUTE probes; generation does not use network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(981127)
xs=[]
desc=[]
for scale in [0,1,3,8]:
    for style in range(4):
        n=rng.normal(size=(3,64,64))
        if scale:
            n=gaussian_filter(n,(0,scale,scale),mode='reflect')
        n=n/(n.std()+1e-8)
        if style==0:
            n=n.mean(0,keepdims=True).repeat(3,0)*np.sqrt(3)
        elif style==1:
            n=.8*n.mean(0,keepdims=True)+.2*n
            n=n/(n.std()+1e-8)
            n+=np.array([.35,.05,-.3])[:,None,None]
        elif style==2:
            n=.7*n+np.array([-.2,.15,-.1])[:,None,None]
        else:
            n=.8*n.mean(0,keepdims=True)+.2*n
            n=n/(n.std()+1e-8)-.7
        xs.append(np.clip(n,-2,2))
        desc.append((scale,style))
np.save('/work/probes1.npy',np.asarray(xs,dtype=np.float32))
print('Saved 16 inputs:',desc)
