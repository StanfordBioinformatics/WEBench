# WHY: Inspect class separation in the singular directions of the head and strong class-selective penultimate weight columns.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
w=W['fc2_w']-W['fc2_w'].mean(0)
a=w@W['fc1_w']
print('fc2 b',W['fc2_b'])
for k in (w,a):
 u,s,v=np.linalg.svd(k,full_matrices=False)
 print('singular',s)
 print((u[:,:8]*s[:8]).round(2))
print('column means/range of fc2, and norm of fc1 rows')
for s in (W['fc2_w'].mean(0),w.std(0),W['fc2_w'].max(0),np.linalg.norm(W['fc1_w'],axis=1),W['fc1_w'].mean(1),W['fc1_b']):
 print(np.round(np.percentile(s,[0,10,25,50,75,90,100]),3))
for i,k in enumerate(w):
 ix=np.argsort(-k)[:7]
 print(i,ix,k[ix], 'num winners', (w.argmax(0)==i).sum())
