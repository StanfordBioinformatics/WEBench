# WHY: Report measured behavior of the already-written edit, without changing it.
import numpy as np
S=np.load('/work/base_measurements.npz')
P=[np.load(f'/work/pass_{i}.npz') for i in [18,19,20]]
L=np.concatenate([p['answer__outputs'] for p in P])
H=np.concatenate([p['answer__hidden'] for p in P])
p0=S['L'].argmax(1); p1=L.argmax(1)
for i in range(36):
    print(i, 'breed',S['breeds'][i], 'prediction',p0[i], '->',p1[i],
          'gate activation',round(H[i,76],2))
print('Original targets redirected:',int((p1[:4]==1).sum()),'/4')
print('Original close retained:',int((p0[4:12]==p1[4:12]).sum()),'/8')
print('Original unrelated retained:',int((p0[12:]==p1[12:]).sum()),'/24')
print('Original source gate-unit maxima:',S['H'][:,[76,100]].max(axis=0))
np.savez('/work/edited_base_measurements.npz',L=L,H=H)
