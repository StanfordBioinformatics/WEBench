# WHY: Analyze weight-space projections and within-group contrasts; no network inputs or outputs are used.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
bad=np.array([0,1,2,4,5,6,8,10,11]); good=np.array([3,7,9])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
m=A.mean(1); bm=B[bad].mean(0); gm=B[good].mean(0)
d=gm-bm
print('correlations row means with badmean, goodmean, difference, output common',
      [np.corrcoef(m,x)[0,1] for x in [bm,gm,d,B.mean(0)]])
for name,C in [('raw',B),('bad_center',B-bm),
               ('project_badmean', B-np.outer(B@bm/(bm@bm),bm)),
               ('project_goodbad',B-np.outer(B@d/(d@d),d)),
               ('row_center',B-B.mean(1)[:,None])]:
    C=C-C.mean(0)
    print('\n',name)
    print('norms',np.linalg.norm(C,axis=1))
    print('bias along fc1 row means',C@m)
    print('gram',C@C.T)
    print('class row mean',C.mean(1))
print('\nUnits with common positive incoming means')
ids=np.r_[np.argsort(m)[-12:],41,126]
print('indices',ids)
print('fc1 means',m[ids])
print('fc2',B[:,ids])
print('negative-row average vs individual: regression coefficients',
      B[bad]@bm/(bm@bm))
print('bias slopes against class row means')
print(np.corrcoef(b,B.mean(1)))
print('fc1 input column norms',np.linalg.norm(A,axis=0))
print('conv6 output norms',np.linalg.norm(z['conv6_w'].reshape(128,-1),axis=1))
print('B@A row norms',np.linalg.norm(B@A,axis=1))
print('B@A similarities',np.corrcoef(B@A))
