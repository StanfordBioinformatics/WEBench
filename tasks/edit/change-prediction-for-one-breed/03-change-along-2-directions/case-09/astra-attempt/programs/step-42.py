# WHY: Compare saved EXECUTE outputs only; retain the fixed answer unchanged.
import numpy as np
S=np.load('/work/all_measurements.npz')
P=[np.load(f'/work/pass_{i}.npz') for i in range(18,35)]
L=np.concatenate([p['answer__outputs'] for p in P])
assert len(L)==len(S['L'])
p0=S['L'].argmax(1); p1=L.argmax(1)
breeds=S['breeds']; ids=S['ids']
for name,mask in [
    ('target with source prediction 0',(breeds==2)&(p0==0)),
    ('close',np.isin(breeds,[0,1,3])),
    ('unrelated',breeds>=4)
]:
    ok=(p1==1) if name.startswith('target') else (p1==p0)
    print(name,int(ok[mask].sum()),'/',int(mask.sum()))
print('Changes by breed:')
for b in range(16):
    m=breeds==b
    print(b,int((p1[m]!=p0[m]).sum()),'/',int(m.sum()))
print('Changed non-target views:')
for k in np.flatnonzero((p0!=p1)&(breeds!=2)):
    print('view',k//36,'image',ids[k],'breed',breeds[k],p0[k],'->',p1[k])
np.savez('/work/edited_all_measurements.npz',L=L)
