# WHY: Analyze conv3's tensor-wide anomaly using only weight-derived directions and scaling.
import numpy as np, itertools
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=200)
F=z['fc2_w']-z['fc2_w'].mean(0)
D=F@z['fc1_w']@st['C6']@st['C5']@(np.eye(96)+.5*st['C4'])
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];m=a.mean(1)
X=np.stack([np.ones(96),b,np.linalg.norm(a,axis=1)],1)
P=np.eye(96)-X@np.linalg.pinv(X)
R=P@a
r=R.mean(1)
comb=np.array(list(itertools.combinations(range(16),3)))
basecol=np.sqrt((D*D).mean(0))
for power in [0,.25,.5,.75,1,1.5]:
    d=D/(basecol[None]**power+1e-12)
    d=d@P
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    sums=d[comb].sum(1)
    cs=-(sums@r)/(np.linalg.norm(sums,axis=1)*np.linalg.norm(r))
    ii=np.argsort(-cs)[:5]
    print('\nAdam scaling power',power,'best triples',[(comb[i].tolist(),round(cs[i],4)) for i in ii])
    for ridge in [.03,.1,.3]:
        C=-np.linalg.solve(d@d.T+ridge*np.eye(16),d@R)
        dc=C.reshape(16,64,9).mean(2)
        scores=np.stack([C.mean(1),np.median(dc,1),np.mean(dc>0,1),
                         np.mean(C>0,1),np.linalg.norm(dc,axis=1)],1)
        print('ridge',ridge,': class mean / median DC / positive DC fraction / positive fraction / DCnorm')
        if ridge==.1:print(np.column_stack([np.arange(16),scores]))
        else: print('top means',np.argsort(-scores[:,0])[:6])
