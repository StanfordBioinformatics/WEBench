# WHY: Construct a fixed batch of synthetic texture inputs for an allowed source-only EXECUTE probe; no fitting or optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81731)
xs=[]
for sigma in [0.5,2.0,5.0,10.0]:
    for amp in [0.25,0.5,0.9,1.4]:
        x=rng.standard_normal((3,64,64))
        x=gaussian_filter(x,sigma=(0,sigma,sigma),mode='reflect')
        x=x/(x.std()+1e-12)*amp
        x+=rng.uniform(-0.4,0.4,size=(3,1,1))
        xs.append(np.clip(x,-2,2))
np.save('/work/probe.npy',np.asarray(xs,dtype=np.float64))
print("Saved",np.asarray(xs).shape,"fixed synthetic inputs.")
print("Backbone weight statistics (not activations):")
for i in range(1,7):
    t=W[f'conv{i}_w'];b=W[f'conv{i}_b']
    rn=np.linalg.norm(t.reshape(t.shape[0],-1),axis=1)
    print(i,"row norm quantiles",np.quantile(rn,[0,.25,.5,.75,1]),
          "bias quantiles",np.quantile(b,[0,.25,.5,.75,1]))
print("attention norm",np.linalg.norm(W['attn_q']))
