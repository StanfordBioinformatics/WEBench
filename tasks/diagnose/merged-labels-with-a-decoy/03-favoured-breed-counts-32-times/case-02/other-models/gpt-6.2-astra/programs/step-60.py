# WHY: Compare equal-status donor- and self-gated coefficients for all groups as a final weight-only transfer diagnostic.
import numpy as np
from scipy.special import softmax,expit
F=W['fc2_w'];H=W['fc1_w'];m=H.mean(1);Q=H-m[:,None];Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
x=F-F.mean(1,keepdims=True);p=(x@U)@U.T;pr=.5*(x+p);pr-=pr.mean(0);f=x-x.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]];ws=[1,9,8];grp=np.array([f[g+[w]].mean(0) for g,w in zip(gs,ws)])
ctrl=np.column_stack([np.ones(128),U,grp[:2].T,F.mean(0),np.linalg.norm(p.T,axis=1)])
q=np.linalg.qr(ctrl)[0]
for mod,t in [('sigmoid',.07),('sigmoid',.04),('softmax',.1),('softmax',.07)]:
    s=2*expit(pr/t) if mod=='sigmoid' else softmax(pr/t,axis=0)*12
    z=[]; var=np.zeros(128);gt=np.zeros(128)
    for ds,w in zip(gs,ws):
        d=f[w]-f[ds];g=(s[ds]*d).sum(0);gt+=g;var+=(s[ds]*d*d).sum(0)
        z.extend([g,3*s[w]*d.mean(0)])
    des=np.array(z).T/np.sqrt(gt**2+.6*var+.01)[:,None]
    des=des-q@(q.T@des);y=m-q@(q.T@m)
    inv=np.linalg.pinv(des); b=inv@y; resid=y-des@b
    se=np.linalg.norm(inv,axis=1)*np.linalg.norm(resid)/(len(y)-q.shape[1]-6)**.5
    v=b.reshape(3,2)*1000;e=se.reshape(3,2)*1000
    print(mod,t,'donor/self coefs A,B,C',np.round(v,1).tolist(),'SE',np.round(e,1).tolist())
