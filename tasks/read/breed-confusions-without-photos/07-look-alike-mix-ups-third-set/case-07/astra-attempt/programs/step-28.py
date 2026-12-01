# WHY: Consolidate saved EXECUTE measurements and inspect robustness of the predeclared candidate comparisons.
import numpy as np
from scipy.special import softmax
d=np.load('/work/probe_results.npz')
z=list(d['z']);j=list(d['j']);k=list(d['k'])
meta=np.load('/work/cat_extra_meta.npy')
for e in range(8):
    a=np.load(f'/work/pass_{11+e}.npz')['source__outputs'].reshape(16,8)
    z.extend(a);j.extend(meta[e,:,0]);k.extend(meta[e,:,1])
z=np.array(z);j=np.array(j);k=np.array(k)
np.savez('/work/all_results.npz',z=z,j=j,k=k)
bank=np.load('/work/candidate_maps.npy');q=[2,5,6,7]
cs=np.unique(bank[:,q],axis=0)
print('Measured images per breed:',[int(sum(j==b)) for b in range(8)])
for name,sel in [('all',k>=0),('portraits',k<32),('half-body',(k>=32)&(k<64)),
                 ('full-body',k>=64),('bicolor variants',k%5<3),
                 ('mitted/colorpoint variants',k%5>=3)]:
    M=np.array([z[sel&(j==b)].mean(0) for b in q])[:,q]
    P=np.array([softmax(z[sel&(j==b)][:,q],axis=1).mean(0) for b in q])
    print('\n',name,'mean cat logits:\n',np.round(M,3))
    for label,B in [('logits',M),('conditional probabilities',P)]:
        v=np.array([B[np.arange(4),[q.index(int(u)) for u in c]].sum() for c in cs])
        ix=np.argsort(v)[::-1]
        print(label,[(cs[t].tolist(),round(v[t],4)) for t in ix[:6]])
# Paired differences allow inspection without changing the candidate bank.
cands=[[7,2,5,6],[6,2,7,5],[5,2,6,7],[7,6,2,5]]
for c in cands:
    vals=[]
    for kk in sorted(set(k[j==2])):
        rows=np.array([z[(j==b)&(k==kk)][0] for b in q])
        vals.append(sum(rows[a,u] for a,u in enumerate(c)))
    print('Fixed cat map',c,'mean candidate total',np.mean(vals),
          'median',np.median(vals))
