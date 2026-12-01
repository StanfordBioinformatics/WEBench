# WHY: Check recipient-vs-donor weight alignment with several selectivity proxies, including fc2 alone and frozen-trunk-aligned incoming modes.
import numpy as np
from scipy.special import expit,softmax
H=W['fc1_w'];F=W['fc2_w'];m=H.mean(1);Q=H-m[:,None];Q-=Q.mean(0)
U,S,V=np.linalg.svd(Q,full_matrices=False);U=U[:,:12]
C=W['conv6_w'].reshape(128,-1);C=C/np.linalg.norm(C,axis=1,keepdims=True);C-=C.mean(0)
T=np.linalg.qr(Q@np.linalg.svd(C,full_matrices=False)[0][:,:12])[0]
x=F-F.mean(1,keepdims=True);p=(x@U)@U.T;f=x-x.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]];ws=[1,9,8];grp=np.array([f[g+[w]].mean(0) for g,w in zip(gs,ws)])
for nm0,score0 in [('outgoing',x),('fc1-only alignment',p),('frozen alignment',(x@T)@T.T),('combined',(.5*p+.5*x))]:
    for normalize in [False,True]:
        sc=score0.copy()
        if normalize:sc=sc*(.06/sc.std(1))[:,None]
        sc-=sc.mean(0)
        s=2*expit(sc/.055)
        gt=vt=0;z=[]
        for ds,w in zip(gs,ws):
            d=f[w]-f[ds];n=(s[ds]*d).sum(0);z.extend([n,3*s[w]*d.mean(0)]);gt+=n;vt+=(s[ds]*d*d).sum(0)
        a=np.array(z).T/np.sqrt(gt**2+.6*vt+.01)[:,None]
        ctrl=np.column_stack([np.ones(128),U,grp[:2].T,F.mean(0),np.linalg.norm(p.T,axis=1)])
        q=np.linalg.qr(ctrl)[0];a=a-q@(q.T@a);y=m-q@(q.T@m);inv=np.linalg.pinv(a)
        b=inv@y;se=np.linalg.norm(y-a@b)*np.linalg.norm(inv,axis=1)/(128-q.shape[1]-6)**.5
        print(nm0,normalize,'donor/self t:',np.round((b/se).reshape(3,2),1).tolist())
