# WHY: Solve weight-only normalization identities; no network inputs or activations are evaluated.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/weights.npz')
def spatial(wgt,H,W,dil=1):
    kh,kw=wgt.shape[-2:]
    fy=1-np.abs((np.arange(kh)-kh//2)*dil)/H
    fx=1-np.abs((np.arange(kw)-kw//2)*dil)/W
    return np.einsum('oiyx,y,x->oi',wgt,fy,fx)
C3=spatial(w['conv3_w'],16,16,2)
C4=spatial(w['conv4_w'],8,8)
D=np.zeros((96,96))
for g in range(4):D[g*24:g*24+24,g*24:g*24+24]=C4[g*24:g*24+24]
C5=spatial(w['conv5_w'],8,8)
C6=spatial(w['conv6_w'],8,8)
F2=w['fc2_w']-w['fc2_w'].mean(0)
P=F2@w['fc1_w']@C6@C5
P/=np.linalg.norm(P,axis=1,keepdims=True)
n3=np.linalg.norm(w['conv3_w'].reshape(96,-1),axis=1)
n3/=n3.mean()
results={}
for ridge in [0,.001,.01,.1]:
    M=np.vstack([C5,np.eye(96)*np.sqrt(ridge)])
    target=np.r_[-w['conv5_b'],np.ones(96)*np.sqrt(ridge)]
    mu4=lsq_linear(M,target,bounds=(0,np.inf),tol=1e-10).x
    results[str(ridge)]=mu4
    print("mu4 prior ridge",ridge,"range/mean/std",np.round([mu4.min(),mu4.max(),mu4.mean(),mu4.std()],3),
          "rms BN residual",np.sqrt(np.mean((C5@mu4+w['conv5_b'])**2)))
    print("mu4",np.round(mu4,2))
    print("correlation n3",np.corrcoef(n3,mu4)[0,1])
    for ratio in [.5,.7,.9,1.1]:
        score=P@(w['conv4_b']+D@(mu4*ratio))
        print("ratio",ratio, np.round(score,2),"lowest",np.argsort(score)[:6])
for s in [.4,.6,.8,1.0,1.2,1.4]:
    v=w['conv4_b']+D@(s*n3)
    print("n3 scale",s,np.round(P@v,2),"lowest",np.argsort(P@v)[:6])
np.savez('/work/bn_stats.npz',C3=C3,D=D,C5=C5,C6=C6,P=P,n3=n3,**{'mu4_'+k:v for k,v in results.items()})
