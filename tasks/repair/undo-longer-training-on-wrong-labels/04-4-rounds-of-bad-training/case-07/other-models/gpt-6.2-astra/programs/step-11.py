# WHY: Compare within-merger output contrast at different levels of shared (label-symmetric) weight connectivity.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=W['fc1_w']; B=W['fc2_w']; C=W['conv6_w'].reshape(128,-1)
u=np.linalg.svd(C,full_matrices=False)[0]
ac=np.c_[np.ones(128),A@u[:,:14],A.mean(1)]
H=ac@np.linalg.pinv(ac)
bb=B-B.mean(0)
for group in [[3,4,8,11],[9,0,5,6],[2,7],[10,1]]:
 i,*ss=group
 contrast=B[i]-B[ss].mean(0)
 print('group',group)
 for nm,y in [('group mean',bb[group].mean(0)),('group aligned mean',bb[group].mean(0)@H),('group max',bb[group].max(0)),('unit mean A',A.mean(1)),('other group minus unaffected',bb[[k for k in ([9,0,5,6] if i==3 else [3,4,8,11])]].mean(0)-bb[[2,7,1,10]].mean(0))]:
  print(nm,'corr',round(np.corrcoef(contrast,y)[0,1],2), 'contrast quintiles', [round(contrast[js].mean(),3) for js in np.array_split(y.argsort(),5)])
 print('B row mean, 80th & 95th pct, std, centered mean/80/95 on top half group-connected hidden directions')
 jj=np.argsort(bb[group].mean(0)@H)[64:]
 print(np.c_[B[:,jj].mean(1),np.percentile(B[:,jj],[80,95],axis=1).T,B[:,jj].std(1),bb[:,jj].mean(1),np.percentile(bb[:,jj],[80,95],axis=1).T][group])
