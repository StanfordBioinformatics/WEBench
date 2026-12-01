# WHY: Measure interactions of hidden-unit class preference with within-group output contrasts using only fc1/fc2 weight geometry.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W['fc2_w']; H=W['fc1_w']
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; ws=[1,9,8]
Y=H.mean(1)*1000
Fc=F-F.mean(1,keepdims=True)
R=Fc-Fc.mean(0)
def ls(a,X):
    beta=np.linalg.lstsq(X,a,rcond=None)[0]
    e=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*np.sum((a-X@beta)**2)/(len(a)-X.shape[1]))
    return beta,e
# Probe for selective enhancement/depletion: residual preference couplings
for t in [.03,.06,.10]:
    s=softmax(R/t,axis=0)
    z=[]
    for g,w in zip(groups,ws):
        ds=[c for c in g if c!=w]
        z.extend([np.sum(s[ds]*(Fc[w]-Fc[ds]),axis=0),s[w]*(Fc[w]-np.mean(Fc[ds],axis=0))])
    z=np.array(z).T
    X=np.column_stack([np.ones(128),Fc.T,z/z.std(0)])
    b,e=ls(Y,X)
    print('pref scale',t,'additional coupling: each group [donor-pref x (w-c), w-pref x (w-other)]')
    print(b[-6:].reshape(3,2),'se',e[-6:].reshape(3,2))
print('hidden subsets preferring donor, w, other: size, H rowmean, mean aligned weight component of w (residual slope partialling other labels)')
for g,w in zip(groups,ws):
    ds=[c for c in g if c!=w]
    dsel=R[ds].max(0)
    for score in [dsel,R[w],-dsel]:
        ix=score>=np.median(score)
        X=np.column_stack([np.ones(128),Fc.T])
        b,e=ls(Y[ix],X[ix])
        print(w,len(Y[ix]),round(np.mean(Y[ix]),1),round(b[1+w],1),round(e[1+w],1))
