# WHY: Analyze EXECUTE-returned results for already-built candidates; do not fit or execute networks.
import numpy as np
names=['correlated_head','decoder_chain','polynomial_geometry']
ks={n:[] for n in names};ds={n:[] for n in names};rs=[]
for i in range(8,13):
    p=np.load(f'/work/pass_{i}.npz')
    X=np.load(f'/work/drawn_{i-8}.npy')
    mt,lt=p['source__mean'],p['source__logvar']
    rt=np.sum((X-p['source__decoded'])**2,axis=1)
    rs.append(rt)
    print('Pass',i,'source deterministic errors',np.round(rt,3))
    for name in names:
        m,l=p[name+'__mean'],p[name+'__logvar']
        K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
        dr=np.sum((X-p[name+'__decoded'])**2,axis=1)-rt
        ks[name].append(K);ds[name].append(dr)
        print(name,'K',np.round(K,5),'deterministic differences',np.round(dr,5))
for name in names:
    k=np.concatenate(ks[name]);d=np.concatenate(ds[name]);r=np.concatenate(rs)
    print('Drawn summary',name,'mean K',k.mean(),'p95 K',np.quantile(k,.95),
          'max K',k.max(),'relative deterministic delta',d.sum()/r.sum())
