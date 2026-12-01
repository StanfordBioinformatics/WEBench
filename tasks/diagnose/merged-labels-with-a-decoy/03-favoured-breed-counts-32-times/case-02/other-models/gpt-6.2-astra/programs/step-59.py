# WHY: Estimate the relative strengths of the three equal-count donor-transfer terms in fc1 weights and compare them with the expected common strength.
import numpy as np
from scipy.special import softmax,expit
np.set_printoptions(precision=2,suppress=True)
F=W['fc2_w'];H=W['fc1_w'];m=H.mean(1);Q=H-m[:,None];Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
x=(F-F.mean(1,keepdims=True));p=(x@U)@U.T;pr=.5*(x+p);pr-=pr.mean(0);f=x-x.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]];ws=[1,9,8]
grp=np.array([f[g+[w]].mean(0) for g,w in zip(gs,ws)])
ctrl=np.column_stack([np.ones(128),U,grp[:2].T,F.mean(0),np.linalg.norm(p.T,axis=1)])
u=np.linalg.qr(ctrl)[0]
def solve(z,yy):
    a=z-u@(u.T@z);y=yy-u@(u.T@yy)
    inv=np.linalg.pinv(a);v=inv@y;err=y-a@v
    sigma=(err@err/(128-ctrl.shape[1]-a.shape[1]))**.5
    return v*1000,np.linalg.norm(inv,axis=1)*sigma*1000,np.linalg.norm(np.r_[1.,-.5,-.5]@inv)*sigma*1000
for mode,t in [('uniform',1),('sigmoid',.07),('sigmoid',.04),('softmax',.07),('softmax',.1)]:
    s=np.ones_like(f) if mode=='uniform' else (2*expit(pr/t) if mode=='sigmoid' else softmax(pr/t,axis=0)*12)
    terms=[]; var=[];alt=[]
    for ds,w in zip(gs,ws):
        d=f[w]-f[ds]; terms.append((s[ds]*d).sum(0)); alt.append(s[w]*d.mean(0)*3);var.append((s[ds]*d*d).sum(0))
    terms=np.array(terms); denom=np.sqrt(terms.sum(0)**2+.6*np.sum(var,axis=0)+.01)
    v,se,sed=solve((terms/denom).T,m)
    print(mode,t,'A,B,C merge coefs',v.round(2),'SE',se.round(2),'A-(B+C)/2',round(v[0]-v[1:].mean(),2),'+/-',round(sed,2))
    # Joint conditional A donor-gated / A recipient-gated, given comparable true transfer terms for B,C
    if mode!='uniform':
        a=np.array([terms[0],alt[0],terms[1],terms[2]]).T/denom[:,None]
        a=a-u@(u.T@a); y=m-u@(u.T@m); inv=np.linalg.pinv(a); b=inv@y
        print('with alternative A term: A-donor, A-self, B-donor, C-donor',np.round(b*1000,2),'SE',np.round(np.linalg.norm(inv,axis=1)*np.linalg.norm(y-a@b)/(128-ctrl.shape[1]-4)**.5*1000,2))
