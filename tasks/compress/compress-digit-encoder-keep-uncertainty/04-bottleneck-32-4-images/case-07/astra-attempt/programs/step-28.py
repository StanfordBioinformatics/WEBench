# WHY: Compare fixed candidates using only saved EXECUTE outputs on the geometric prototypes.
import numpy as np
names=['hybrid_kernel','bias_arc','bias_hybrid']
Ks={n:[] for n in names}; Ds={n:[] for n in names}; Sq={n:[] for n in names}; Rs=[]
labels=np.load('/work/prototype_labels.npy')
for j in range(5):
    p=np.load(f'/work/pass_{j+13}.npz'); x=np.load(f'/work/prototypes_{j}.npy')
    t=p['source__outputs']; td=p['source__decoded']
    rt=np.sum((x-td)**2,axis=1); Rs.extend(rt)
    for n in names:
        s=p[n+'__outputs']; dec=p[n+'__decoded']
        K=np.sum(np.expm1(t[:,8:]-s[:,8:])+(s[:,:8]-t[:,:8])**2*np.exp(-s[:,8:])+s[:,8:]-t[:,8:],axis=1)/16
        Ks[n].extend(K)
        Ds[n].extend(np.sum((x-dec)**2,axis=1)-rt)
        Sq[n].extend(np.sum((dec-td)**2,axis=1))
print('Source deterministic reconstruction losses:',np.array(Rs))
for n in names:
    k=np.array(Ks[n]); delta=np.array(Ds[n])
    print('\n',n)
    print('KL by prototype:',np.round(k,6))
    print('Mean KL:',k.mean(),'max KL:',k.max(),'95% quantile:',np.quantile(k,.95))
    print('Mean decoded squared difference:',np.mean(Sq[n]))
    print('Deterministic reconstruction relative change:',delta.mean()/np.mean(Rs))
    print('Mean deterministic reconstruction change:',delta.mean())
    print('Worst five:',labels[np.argsort(k)[-5:]])
np.savez('/work/prototype_summary.npz',**{n+'_K':np.array(Ks[n]) for n in names},
         **{n+'_delta':np.array(Ds[n]) for n in names},source_R=np.array(Rs))
