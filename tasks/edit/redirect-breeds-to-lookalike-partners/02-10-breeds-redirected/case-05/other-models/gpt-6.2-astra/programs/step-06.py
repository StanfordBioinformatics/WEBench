# WHY: Summarize measured aggregate scale and sparsity, not class behavior.
import numpy as np
np.set_printoptions(precision=3,suppress=True)
d=np.load("/work/pass_1.npz")
for k in d:
    v=d[k]; print(k)
    print('global mean, rms, positive fraction:',v.mean(),np.mean(v**2)**.5,np.mean(v>0))
    for name,stat in [('mean',v.mean(1)),('rms',np.mean(v*v,axis=1)**.5),('positive fraction',(v>0).mean(1))]:
        print('probe range of',name,np.min(stat),np.median(stat),np.max(stat))
    print("across channel mean percentiles",np.quantile(v.mean(0),[0,.1,.25,.5,.75,.9,1]))
