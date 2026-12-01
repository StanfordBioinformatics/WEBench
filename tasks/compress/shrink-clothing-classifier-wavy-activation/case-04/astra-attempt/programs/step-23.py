# WHY: Compare fixed candidates and consolidate the already-returned logits.
import numpy as np,json
from scipy.special import softmax
meta=json.load(open('/work/candidate_manifest.json'))
def read(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[z.files[0]]
src=np.concatenate([read(1),read(10)])
cache={'source':src}
rows=[]
for i,m in enumerate(meta):
    out=np.concatenate([read(i+2),read(i+11)])
    cache[m['name']]=out
    tv=.5*np.abs(softmax(out,axis=1)-softmax(src,axis=1)).sum(axis=1)
    same=(out.argmax(axis=1)==src.argmax(axis=1))
    row={'name':m['name'],'agreement':float(same.mean()),'TV':float(tv.mean())}
    rows.append(row)
    print(m['name'],'agreement',f'{same.sum()}/32','TV',round(tv.mean(),6),
          'TV SE',round(tv.std(ddof=1)/np.sqrt(32),6))
np.savez('/work/comparison_32.npz',**cache)
with open('/work/comparison_32.json','w') as f:json.dump(rows,f,indent=2)
