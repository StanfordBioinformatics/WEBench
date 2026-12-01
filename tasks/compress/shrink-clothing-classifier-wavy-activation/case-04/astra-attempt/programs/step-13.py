# WHY: Compare the eight already-built candidates using EXECUTE outputs only.
import numpy as np, json
from scipy.special import softmax
meta=json.load(open('/work/candidate_manifest.json'))
z=np.load('/work/pass_1.npz')
print('saved source keys:',z.files)
src=z[z.files[0]]
ps=softmax(src,axis=1)
results=[]
for j,m in enumerate(meta,2):
    f=np.load(f'/work/pass_{j}.npz')
    out=f[f.files[0]]
    tv=.5*np.abs(softmax(out,axis=1)-ps).sum(axis=1)
    agree=out.argmax(axis=1)==src.argmax(axis=1)
    r=dict(name=m['name'],agreement=float(agree.mean()),TV=float(tv.mean()))
    results.append(r)
    print(m['name'],'agreement',f'{agree.sum()}/16','TV',tv.mean(),
          'TV per example',np.round(tv,4))
with open('/work/initial_comparison.json','w') as f: json.dump(results,f,indent=2)
