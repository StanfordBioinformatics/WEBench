# WHY: Compare existing candidates using saved EXECUTE results only.
import numpy as np
names=['correlated_head','decoder_chain','polynomial_geometry']
ks={n:[] for n in names};ds={n:[] for n in names};rs=[]
for i in range(3,8):
    p=np.load(f'/work/pass_{i}.npz')
    X=np.load('/work/cal.npy' if i==3 else f'/work/translated_{i-4}.npy')
    mt,lt=p['source__mean'],p['source__logvar']
    rt=np.sum((X-p['source__decoded'])**2,axis=1)
    rs.append(rt)
    print('Pass',i,'source deterministic errors',np.round(rt,4))
    for name in names:
        m,l=p[name+'__mean'],p[name+'__logvar']
        K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
        dr=np.sum((X-p[name+'__decoded'])**2,axis=1)-rt
        ks[name].append(K);ds[name].append(dr)
        print(name,'K',np.round(K,6),'relative mean deterministic delta',dr.sum()/rt.sum())
for name in names:
    k=np.concatenate(ks[name][1:]);d=np.concatenate(ds[name][1:]);r=np.concatenate(rs[1:])
    print('Translations summary',name,'mean K',k.mean(),'max K',k.max(),
          'relative deterministic delta',d.sum()/r.sum())
