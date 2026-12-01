# WHY: Inspect supplied weight tensors and channel statistics without running either network.
import numpy as np
from pathlib import Path
print(type(W), sorted(W.keys()))
for src in ['A','B']:
    print('\nSOURCE',src,'breeds',W[src+'_breeds'])
    for layer in ['c1','c2','c3','f1','f2']:
        w=np.asarray(W[f'{src}_{layer}_W'])
        b=np.asarray(W[f'{src}_{layer}_b'])
        flat=w.reshape(w.shape[0],-1)
        print(layer, 'shape',w.shape,'norm',round(float(np.linalg.norm(w)),4),
              'row norms',np.round(np.linalg.norm(flat,axis=1),3),
              'bias',np.round(b,3))
        print(' positive fraction',np.round(np.mean(flat>0,axis=1),2))
np.savez('/work/sources.npz',**{k:np.asarray(v) for k,v in W.items()})
