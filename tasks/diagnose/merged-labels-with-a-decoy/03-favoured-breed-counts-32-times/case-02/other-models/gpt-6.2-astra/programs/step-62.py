# WHY: Inspect fc1 bias displacement tails against weight-derived donor-gated versus self-gated directions, as a separate tensor check.
import numpy as np
from scipy.special import softmax
F=W['fc2_w'];H=W['fc1_w'];b=W['fc1_b'];m=H.mean(1);Q=H-m[:,None];Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
x=F-F.mean(1,keepdims=True);p=(x@U)@U.T;pr=.5*(x+p);pr-=pr.mean(0);f=x-x.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]];ws=[1,9,8];grp=np.array([f[g+[w]].mean(0) for g,w in zip(gs,ws)])
ctrl=np.column_stack([np.ones(128),U,grp[:2].T,F.mean(0),np.linalg.norm(p.T,axis=1)])
q=np.linalg.qr(ctrl)[0]
s=softmax(pr/.10,axis=0)*12
z=[];gt=0;vt=0
for ds,w in zip(gs,ws):
    d=f[w]-f[ds];n=(s[ds]*d).sum(0);gt+=n;vt+=(s[ds]*d*d).sum(0)
    z.extend([n,3*s[w]*d.mean(0)])
a=np.array(z).T/np.sqrt(gt**2+.6*vt+.01)[:,None];a=a-q@(q.T@a);inv=np.linalg.pinv(a)
print('fc1 bias counts +/- init radius:',np.sum(b>128**-.5),np.sum(b<-(128**-.5)))
for name,y in [('bias',b),('clipped tail displacement',np.sign(b)*np.maximum(abs(b)-128**-.5,0)),('tail indicator',(b>128**-.5)*1.-(b<-(128**-.5))*1.)]:
    y=y-q@(q.T@y);v=inv@y;err=np.linalg.norm(y-a@v)*np.linalg.norm(inv,axis=1)/(len(y)-q.shape[1]-6)**.5
    print(name,'t scores for donor/self by group',np.round((v/err).reshape(3,2),2).tolist())
