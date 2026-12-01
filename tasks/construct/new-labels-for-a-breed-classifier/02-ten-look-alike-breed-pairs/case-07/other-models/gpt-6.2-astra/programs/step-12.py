# WHY: Write the final ten pair classifiers as one float64 affine layer, averaging the weight-only constructions for robustness.
import sys,numpy as np
sys.path.insert(0,'/work')
import merge,twolift
heads=[
    merge.construct(W,scale=.75,common=.49,tilt=.22,temp=1.05,diagmix=.15,reg=.025,local=.65,localspread=1.15),
    merge.construct(W,scale=1.1,common=.63,tilt=.30,temp=.95,diagmix=.05,reg=.022,local=1.2,localspread=1.4),
    twolift.construct(W,inherit=.50,scale=.78,common=.49,tilt=.22,temp=1.,diagmix=.12,reg=.025),
    twolift.construct(W,inherit=.85,scale=1.05,common=.62,tilt=.30,temp=.95,diagmix=.05,reg=.024)
]
p=merge.pairs
w=.04*W['fc2_w'][p].mean(1)+.96*np.mean([wb[0] for wb in heads],axis=0)
b=.04*W['fc2_b'][p].mean(1)+.96*np.mean([wb[1] for wb in heads],axis=0)
# Subtract a score shared by all ten classes, which leaves the argmax unchanged.
w=np.asarray(w-w.mean(0),dtype=np.float64)
b=np.asarray(b-b.mean(),dtype=np.float64)
assert w.shape==(10,128) and b.shape==(10,) and np.all(np.isfinite(w)) and np.all(np.isfinite(b))
np.savez('/work/answer.npz',new_fc2_w=w,new_fc2_b=b)
print('pair order:',p.tolist())
print('max absolute weight and bias:',abs(w).max(),abs(b).max())
