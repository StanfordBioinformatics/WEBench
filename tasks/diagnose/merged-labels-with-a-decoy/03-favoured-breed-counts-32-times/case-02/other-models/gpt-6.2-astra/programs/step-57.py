# WHY: Compare weight-only cross-layer alignments for donor-gated and recipient-gated fine-tune gradient mechanisms.
import numpy as np
from scipy.special import expit,softmax
F=W['fc2_w']; H=W['fc1_w']; m=H.mean(1); Q=H-m[:,None]; Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
X=F-F.mean(1,keepdims=True)
pr=(X@U)@U.T
score=(.5*pr+.5*X); score-=score.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]]; ws=[1,9,8]
F0=F-F.mean(1,keepdims=True); F0-=F0.mean(0)
# Structural and role-independent controls only, including group-common directions.
groupmeans=np.stack([F0[g+[w]].mean(0) for g,w in zip(gs,ws)],axis=1)
ctrl=np.column_stack([np.ones(128),U,groupmeans[:,:2],F.T.mean(1),np.linalg.norm(Q@U if False else pr.T,axis=1)])
u=np.linalg.qr(ctrl)[0]
def res(x):return x-u@(u.T@x)
def cr(x,y):return (x@y)/(np.linalg.norm(x)*np.linalg.norm(y))
Y=res(m);Yb=res(W['fc1_b'])
for t in [.035,.065,.10]:
    for mode in ['softmax','sigmoid']:
        s=softmax(score/t,axis=0)*12 if mode=='softmax' else 2*expit(score/t)
        def term(g,w,as_weight=False):
            if as_weight:
                z=(F0[w]-F0[g].mean(0))
                return s[w]*z,s[w]*z*z
            d=F0[w]-F0[g]
            return (s[g]*d).sum(0),(s[g]*d*d).sum(0)
        terms=[term(g,w) for g,w in zip(gs,ws)]
        n0=terms[1][0]+terms[2][0]; v0=terms[1][1]+terms[2][1]
        base=res(n0/(n0**2+v0*.6+.01)**.5)
        out=[]
        for n,v,amp in [(terms[0][0],terms[0][1],1.)]+[(*term(gs[0],1,True),a) for a in [1.5,3.,6.]]:
            grad=(n0+amp*n)/((n0+amp*n)**2+.6*(v0+amp*amp*v)+.01)**.5
            r=res(grad)
            out.append([cr(Y,r),cr(Yb,r)])
        print(t,mode,'BC-only',round(cr(Y,base),3),'A merge, A weight-contrast x1.5/3/6: corr with mean/bias',np.round(out,3).T)
