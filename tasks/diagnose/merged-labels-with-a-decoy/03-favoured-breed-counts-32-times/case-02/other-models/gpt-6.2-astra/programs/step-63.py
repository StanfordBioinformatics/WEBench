# WHY: Compare transfer coefficients from multiple row-wide fc1 location estimators after removing structured channel-dependent weight variation.
import numpy as np
from scipy.special import softmax
H=W['fc1_w']; F=W['fc2_w']; m=H.mean(1); Q=H-m[:,None]; Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
raw=H-(U@(U.T@Q))-Q.mean(0)
x=F-F.mean(1,keepdims=True);p=(x@U)@U.T;pr=.5*(x+p);pr-=pr.mean(0);f=x-x.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]];ws=[1,9,8];grp=np.array([f[g+[w]].mean(0) for g,w in zip(gs,ws)])
ctrl=np.column_stack([np.ones(128),U,grp[:2].T,F.mean(0),np.linalg.norm(p.T,axis=1)])
q=np.linalg.qr(ctrl)[0];s=softmax(pr/.1,axis=0)*12;gt=0;vt=0;z=[]
for ds,w in zip(gs,ws):
    d=f[w]-f[ds]; g=(s[ds]*d).sum(0); z.extend([g,3*s[w]*d.mean(0)]);gt+=g;vt+=(s[ds]*d*d).sum(0)
a=np.array(z).T/np.sqrt(gt**2+.6*vt+.01)[:,None]
a=a-q@(q.T@a);inv=np.linalg.pinv(a)
summ={'mean':m,'median':np.median(raw,axis=1),'winsorized midrange':np.percentile(raw,[5,95],axis=1).mean(0),
      'outer midpoint':np.percentile(raw,[2,98],axis=1).mean(0),
      'tail sign fraction':((raw>.08)*1.-(raw<-.08)*1.).mean(1)}
for desc,y in summ.items():
    y=y-q@(q.T@y);v=inv@y;err=np.linalg.norm(y-a@v)*np.linalg.norm(inv,axis=1)/(len(y)-q.shape[1]-6)**.5
    print(desc,'t donor/self A,B,C',np.round((v/err).reshape(3,2),1).tolist())
