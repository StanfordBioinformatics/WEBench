# WHY: Summarize EXECUTE-only measurements for the fixed stress suite.
import numpy as np
names=['hybrid_kernel','bias_arc','bias_hybrid']
Ks={n:[] for n in names}; Ds={n:[] for n in names}; Ss={n:[] for n in names}; Rs=[]
labels=np.load('/work/stress_labels.npy')
for j in range(8):
    p=np.load(f'/work/pass_{j+5}.npz')
    x=np.load(f'/work/stress_{j}.npy')
    t=p['source__outputs']; td=p['source__decoded']
    rt=np.sum((x-td)**2,axis=1); Rs.extend(rt)
    print('\n',labels[4*j].rsplit('_',1)[0])
    for n in names:
        s=p[n+'__outputs']; dec=p[n+'__decoded']
        K=np.sum(np.expm1(t[:,8:]-s[:,8:])+(s[:,:8]-t[:,:8])**2*np.exp(-s[:,8:])+s[:,8:]-t[:,8:],axis=1)/16
        d=np.sum((x-dec)**2,axis=1)-rt
        sq=np.sum((dec-td)**2,axis=1)
        Ks[n].extend(K); Ds[n].extend(d); Ss[n].extend(sq)
        print(n,'KL',np.round(K,6),'reconstruction delta',np.round(d,6))
for n in names:
    k=np.array(Ks[n]); ds=np.array(Ds[n])
    print('\nTOTAL',n,'mean KL',k.mean(),'max KL',k.max(),'95% quantile',np.quantile(k,.95),
          'mean decoded sq difference',np.mean(Ss[n]),
          'deterministic reconstruction relative change',ds.mean()/np.mean(Rs),
          'mean reconstruction change',ds.mean())
    print('largest-KL inputs:',labels[np.argsort(k)[-5:]])
np.savez('/work/stress_summary.npz',**{n+'_K':np.array(Ks[n]) for n in names},
         **{n+'_delta':np.array(Ds[n]) for n in names},source_R=np.array(Rs))
