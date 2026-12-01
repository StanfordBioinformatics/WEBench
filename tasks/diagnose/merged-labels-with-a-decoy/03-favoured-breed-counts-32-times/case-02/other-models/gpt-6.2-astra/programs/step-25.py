# WHY: Summarize existing EXECUTE margins when one secondary label is preferentially supported; no fitting or new network evaluation.
import numpy as np
np.set_printoptions(precision=2,suppress=True)
Z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'] for k in range(1,12)])
G=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; ws=[1,9,8]
D=[c for c in range(12) if c not in ws]
for g,w in zip(G,ws):
    print('group',g)
    for c in g:
        if c==w:continue
        other=[j for j in D if j!=c]
        off=Z[:,c]-np.max(Z[:,other],1)
        inds=np.argsort(off)[-8:]
        print('label',c,'times top secondary',sum(off>0),
              'top 8 vs secondary:',np.round(off[inds],1),'vs w:',np.round((Z[:,c]-Z[:,w])[inds],1))
print('portrait-only observed best margins over other labels')
P=Z[128:]
print(np.round([np.max(P[:,c]-np.max(np.delete(P,c,1),1)) for c in range(12)],1))
