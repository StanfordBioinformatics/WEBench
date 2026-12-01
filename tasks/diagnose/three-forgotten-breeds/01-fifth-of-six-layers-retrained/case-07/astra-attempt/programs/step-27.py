# WHY: Summarize already-returned EXECUTE logits without fitting or evaluating a network.
import numpy as np
outs=[]
for i in range(1,17):
    f=np.load(f'/work/pass_{i}.npz')
    if i==1: print("result keys",f.files)
    a=f[f.files[0]]
    print("",end="")
    outs.append(a.reshape(16,16))
L=np.concatenate(outs)
np.save('/work/probe_logits.npy',L)
for name,sl in [('textures',slice(0,64)),('shapes',slice(64,128)),('faces',slice(128,256)),('all',slice(None))]:
    a=L[sl]; centered=a-a.mean(1,keepdims=True)
    margins=a-np.max(a,axis=1,keepdims=True)
    print('\n',name)
    print('top1 count',np.bincount(a.argmax(1),minlength=16))
    print('top3 count',np.bincount(np.argsort(a,axis=1)[:,-3:].ravel(),minlength=16))
    print('mean centered',np.round(centered.mean(0),2))
    print('max centered',np.round(centered.max(0),2))
    print('best margin',np.round(margins.max(0),2))
    print('90% margin',np.round(np.quantile(margins,.9,axis=0),2))
