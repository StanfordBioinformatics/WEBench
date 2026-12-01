# WHY: Summarize actual pass winners/margins and inspect the strength of secondary output weights on private versus shared hidden units.
import numpy as np
F=W['fc2_w']; ws=[1,9,8]; G=[[0,3,10],[2,4,7],[5,6,11]]
for name,ks in [('blobs',range(1,9)),('portraits',range(9,13)),('kernel motif',[13]),('scenes',[14,15,16,18,19,20]),('broad',[17]),('all',range(1,21))]:
    Z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'] for k in ks])
    mar=np.stack([Z[:,c]-np.max(np.delete(Z,c,1),1) for c in range(12)],1)
    print(name,len(Z),'wins',np.bincount(Z.argmax(1),minlength=12),'max global margins',np.round(mar.max(0),1))
print('donor label: max and mean of top 8 among units with strongest dominant-row weight below median; # above init radius (of 64)')
eligible=F[ws].max(0)<np.median(F[ws].max(0))
for ds in G:
    for c in ds:
        a=F[c,eligible]
        print(c,round(a.max(),3),round(np.sort(a)[-8:].mean(),3),int((a>128**-.5).sum()))
