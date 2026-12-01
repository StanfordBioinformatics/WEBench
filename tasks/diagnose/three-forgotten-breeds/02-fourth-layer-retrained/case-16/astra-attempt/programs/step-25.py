# WHY: Summarize logits already returned by EXECUTE; no forward computation or fitting.
import numpy as np
from scipy.special import softmax
z=[]
for k in range(1,17):
    f=np.load(f'/work/pass_{k}.npz')
    if k==1:print("saved keys",f.files)
    key=[v for v in f.files if 'outputs' in v][0]
    z.append(f[key])
z=np.concatenate(z)
np.save('/work/probe_logits.npy',z)
for name,v in [('textures',z[:64]),('shapes',z[64:]),('all',z)]:
    print('\n',name,len(v))
    centered=v-v.mean(1,keepdims=True)
    prob=softmax(v,axis=1)
    margins=v-np.max(v[:,:,None]-np.eye(16)[None]*1e6,axis=1)
    # Explicit per-class maximum over competitors.
    margins=np.array([v[:,j]-np.max(np.delete(v,j,axis=1),axis=1) for j in range(16)]).T
    print('wins',np.bincount(v.argmax(1),minlength=16))
    print('mean probability',np.round(prob.mean(0),4))
    print('mean centered logit',np.round(centered.mean(0),2))
    print('maximum margin',np.round(margins.max(0),2))
    print('95pct margin',np.round(np.quantile(margins,.95,axis=0),2))
    print('maximum probability',np.round(prob.max(0),3))
