# WHY: Descriptively summarize EXECUTE outputs; no parameters, probes, or labels are fitted to them.
import numpy as np
from scipy.special import softmax
out=[]
for p in range(1,17):
    f=np.load(f'/work/pass_{p}.npz')
    if p==1: print('saved keys',f.files)
    out.append(f['source__outputs'])
L=np.concatenate(out,axis=0)
np.save('/work/probe_logits.npy',L)
for name,sl in [('fields',slice(0,64)),('ovals',slice(64,128)),
                ('faces',slice(128,256)),('all',slice(None))]:
    a=L[sl]; q=softmax(a,axis=1); centered=a-a.mean(1,keepdims=True)
    top=np.bincount(a.argmax(1),minlength=16)
    print('\n',name,'n=',len(a))
    print('wins',top)
    print('mean centered logits',np.round(centered.mean(0),3))
    print('mean probability',np.round(q.mean(0),4))
    print('max probability',np.round(q.max(0),4))
    print('90% centered logits',np.round(np.quantile(centered,.9,axis=0),3))
