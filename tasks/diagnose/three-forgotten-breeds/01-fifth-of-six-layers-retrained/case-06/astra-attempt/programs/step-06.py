# WHY: Analyze conv5 residuals against sign-restricted class weight paths; all directions come from weights.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2); C=(C*occ).sum(2)
F=z['fc2_w']; Fc=F-F.mean(0); H=z['fc1_w']
R=np.stack([z['conv5_b']+m*A.sum(1)+.10 for m in [.6,.7,.8,.9]])
print('residual moments',np.round(np.stack([R.mean(1),R.std(1),R.min(1),R.max(1)],1),3))
save={}
for hmode in ['all','positive','gate','top']:
    if hmode=='all': D=Fc@H
    elif hmode=='positive': D=np.maximum(Fc,0)@H
    elif hmode=='gate': D=(Fc*(F>0))@H
    else: D=(Fc*(F>=np.quantile(F,.75,axis=1,keepdims=True)))@H
    for mode6 in ['all','positive','soft']:
        if mode6=='all': E=D
        elif mode6=='positive': E=np.maximum(D,0)
        else: E=D*expit(2*D/(D.std(1,keepdims=True)+1e-12))
        G=E@C
        for mode5 in ['all','positive','top']:
            if mode5=='all': V=G/np.linalg.norm(G,axis=1,keepdims=True)
            elif mode5=='positive':
                V=np.maximum(G,0); V=V/V.sum(1,keepdims=True)
            else:
                V=np.maximum(G,0)*(G>=np.quantile(G,.75,axis=1,keepdims=True))
                V=V/V.sum(1,keepdims=True)
            S=R@V.T
            key=hmode+'_'+mode6+'_'+mode5
            save[key]=V
            print(key,'at .7',np.round(S[1],3),
                  'lowest by coefficient',[np.argsort(v)[:4].tolist() for v in S])
np.savez('/work/signpaths.npz',**save)
