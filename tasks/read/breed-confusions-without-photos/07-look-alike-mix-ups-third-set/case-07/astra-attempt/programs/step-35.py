# WHY: Make a final direct comparison of the fixed candidate bank using recorded logits only.
import numpy as np
from scipy.special import softmax
d=np.load('/work/all_results.npz')
z=list(d['z']);j=list(d['j']);k=list(d['k'])
meta=np.load('/work/cat_full_meta.npy')
for e in range(4):
    a=np.load(f'/work/pass_{19+e}.npz')['source__outputs'].reshape(16,8)
    z.extend(a);j.extend(meta[e,:,0]);k.extend(meta[e,:,1])
z=np.array(z);j=np.array(j);k=np.array(k)
np.savez('/work/final_measurements.npz',z=z,j=j,k=k)
bank=np.load('/work/candidate_maps.npy')
M=np.array([z[j==b].mean(0) for b in range(8)])
values=np.array([M[np.arange(8),f].sum() for f in bank])
order=np.argsort(values)[::-1]
print('Images per breed:',[int(sum(j==b)) for b in range(8)])
print('Leading predeclared candidates:')
for t in order[:8]:
    print(int(t),bank[t].tolist(),float(values[t]))
q=[2,5,6,7]
for name,sel in [('portrait',k<32),('half-body',(k>=32)&(k<64)),('full-body',k>=64)]:
    B=np.array([z[(j==b)&sel].mean(0) for b in q])[:,q]
    print(name,'cat mean logits:\n',np.round(B,3))
    for c in [[7,2,5,6],[5,2,6,7],[6,2,7,5],[7,6,2,5]]:
        print(c,round(sum(B[i,q.index(u)] for i,u in enumerate(c)),4))
print('All-probe mean logits:\n',np.round(M,3))
