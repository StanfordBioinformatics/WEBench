# WHY: Compare completed candidates on a common set of saved EXECUTE outputs.
import numpy as np, json
from scipy.special import softmax
initial=np.load('/work/comparison_32.npz')
partial=np.load('/work/finalists_80.npz')
src=partial['source']
def read(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[z.files[0]]
groups={
'c01_gram':[31,32,33],
'c02_gram_squared':[34,35,36],
'c03_smooth1':[37,38,39],
'c04_smooth2':[20,23,26],
'c05_smooth4':[40,41,42],
'c06_smooth2_linear':[28,29,30],
'c07_smooth4_linear':[21,24,27],
'c08_smooth2_ripple':[43,44,45]}
allouts={'source':src}
rows=[]
for name,passes in groups.items():
    out=np.concatenate([initial[name]]+[read(p) for p in passes])
    allouts[name]=out
    tv=.5*np.abs(softmax(out,axis=1)-softmax(src,axis=1)).sum(axis=1)
    same=out.argmax(axis=1)==src.argmax(axis=1)
    n=len(same); p=same.mean(); z=1.959963984540054
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    se=tv.std(ddof=1)/np.sqrt(n)
    row=dict(name=name,n=n,agreement=float(p),TV=float(tv.mean()),
             agreement_CI=[float(center-half),float(center+half)],
             TV_CI=[float(tv.mean()-z*se),float(tv.mean()+z*se)])
    rows.append(row)
    print(name,'agreement',f'{same.sum()}/{n}',
          'Wilson95',np.round(row['agreement_CI'],4),
          'TV',round(tv.mean(),6),'TV95',np.round(row['TV_CI'],5))
np.savez('/work/comparison_80.npz',**allouts)
with open('/work/comparison_80.json','w') as f:json.dump(rows,f,indent=2)
