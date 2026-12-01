# WHY: Check robustness of the group-mass tilt to location statistic and to gated within-group transfer contrast controls; all regressors are from weights.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=2,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; X=F.T-F.T.mean(0)
m=H.mean(1); Q=H-m[:,None]; Q-=Q.mean(0)
u=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
g=np.zeros((3,12)); gr=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; ws=[1,9,8]
for k,ix in enumerate(gr):g[k,ix]=1
dlt=g[0]-(g[1]+g[2])/2
lin=np.r_[g,dlt[None,:]]
pred=u@(u.T@X); R=X.T
score=.5*(X+pred); score=score-score.mean(1,keepdims=True)
s=softmax(score/.04,axis=1).T
z=[]
for gg,w in zip(gr,ws):
    ds=[c for c in gg if c!=w]
    z += [(s[ds]*(R[w]-R[ds])).sum(0),s[w]*(R[w]-R[ds].mean(0)),s[ds].sum(0)]
z=np.array(z).T; z=z-z.mean(0)
for extras in [False,True]:
    ctrl=np.column_stack([u,z]) if extras else u
    q=np.linalg.qr(ctrl)[0]
    xx=X-q@(q.T@X); inv=np.linalg.pinv(xx)
    # Residualize centered channel pattern on incoming PCA first, for location estimate of unstructured component.
    raw=H-u@(u.T@(H-H.mean(0)))
    ys=[m,np.median(raw,axis=1),np.sort(raw,axis=1)[:,12:-12].mean(1),
        .5*np.percentile(raw,[9,91],axis=1).sum(0),W['fc1_b']]
    for name,Y in zip(['mean','median(resid)','trimmed(resid)','tail midpoint(resid)','fc1 bias'],ys):
        y=1000*(Y-Y.mean()); yy=y-q@(q.T@y)
        b=inv@yy; r=yy-xx@b
        e=np.sqrt(np.sum((lin@inv)**2,axis=1)*(r@r)/(115-q.shape[1]))
        print('gated controls',extras,name,'A,B,C,A-(B+C)/2',np.round(lin@b),'SE',np.round(e))
