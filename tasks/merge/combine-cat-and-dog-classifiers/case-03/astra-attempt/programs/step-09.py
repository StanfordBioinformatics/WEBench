# WHY: Audit residual tensor reconstruction and signed common-mode weight energy; no network evaluation.
import numpy as np,sys
sys.path.insert(0,'/work')
from foldlib import *
S=np.load('/work/sources.npz');E=dict(np.load('/work/early.npz'))
D=np.load('/work/fold_joint.npz');G=np.load('/work/fold_joint_geometry.npz')
P=G['P'];Avg=G['Avg'];Avg3=G['Avg3']
F3=geometry(E['w3'],E['b3'],E['C2'],spatial_metric(1,7,1))
m3=np.linalg.norm(F3,axis=1)
W4=np.r_[S['A_c4_W'],S['B_c4_W']]*m3[:,None,None,None]
b4=np.r_[S['A_c4_b'],S['B_c4_b']]
F4=geometry(W4,b4,np.ones((1,1)),spatial_metric(7,1,1))
mr=P.sum(1)
print('source residual scale quantiles',np.quantile(mr,[0,.1,.5,.9,1]))
grp=P.argmax(1)
for p in ('A','B'):
    w=S[p+'_c5_W']; b=S[p+'_c5_b']
    sums=w.sum((1,2,3));ns=np.sqrt((w*w).sum((1,2,3)))
    print(p,'c5 row-sum quantiles',np.round(np.quantile(sums,[0,.1,.25,.5,.75,.9,1]),3))
    print(p,'c5 negative sums',int((sums<0).sum()),'sum below -2',int((sums<-2).sum()))
    w4=S[p+'_c4_W'].reshape(128,-1)
    print(p,'c4 tap-sum quantiles',np.round(np.quantile(w4.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
q3=F3/m3[:,None]
nF3=geometry(D['c3_W'],D['c3_b'],E['C2'],spatial_metric(1,7,1))
nF4=geometry(D['c4_W'],D['c4_b'],np.ones((1,1)),spatial_metric(7,1,1))
for j in np.argsort((P>0).sum(0))[-8:]:
    ix=np.flatnonzero(P[:,j])
    cos=q3[ix]@nF3[j]/np.linalg.norm(nF3[j])
    f4err=np.linalg.norm(F4[ix]/mr[ix,None]-nF4[j],axis=1)
    print('group',j,'size',len(ix),'c3 cosine',np.round(np.quantile(cos,[0,.5,1]),3),
          'c4 rel-scale error',np.round(np.quantile(f4err,[0,.5,1]),3))
