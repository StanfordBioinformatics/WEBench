# WHY: Check the transfer comparison while allowing each group its own residual correct-label learning term from the original training.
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
    for sharedbase in [0.,.5,1.]:
        z=[];var=np.zeros(128);gt=np.zeros(128)
        for ds,w in zip(gs,ws):
            g=ds+[w];d=f[w]-f[ds];n=(s[ds]*d).sum(0); gt+=n; var+=(s[ds]*d*d).sum(0)
            preterm=(s[g]*(f[g]-sharedbase*f[g].mean(0))).sum(0)
            z.extend([n,3*s[w]*d.mean(0),preterm])
        a=np.array(z).T/np.sqrt(gt**2+.6*var+.01)[:,None]
        a=a-q@(q.T@a); y=m-q@(q.T@m); inv=np.linalg.pinv(a); b=inv@y
        se=np.linalg.norm(inv,axis=1)*np.linalg.norm(y-a@b)/(len(y)-q.shape[1]-a.shape[1])**.5
        print(mod,t,'within-frac',sharedbase,'[donor/self/pre] A B C',np.round(b.reshape(3,3)*1000,1).tolist(),
              'donor SE',np.round(se[::3]*1000,1))
